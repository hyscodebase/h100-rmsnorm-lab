"""CPU-only planning/source checks and a disabled-by-default exact-output qualifier."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile

import contract as k
import gpu_lock

SUPERVISOR_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


class SupervisorInterrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum
        self.stdout = self.stderr = None
        super().__init__("Supervisor received " + signal.Signals(signum).name)


@contextmanager
def supervisor_handlers():
    previous = {signum: signal.getsignal(signum) for signum in SUPERVISOR_SIGNALS}
    state = {"stopping": False}

    def interrupted(signum, frame):
        if not state["stopping"]:
            state["stopping"] = True
            raise SupervisorInterrupted(signum)

    try:
        for signum in SUPERVISOR_SIGNALS:
            signal.signal(signum, interrupted)
        yield state
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)


@contextmanager
def blocked_spawn_signals():
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, SUPERVISOR_SIGNALS)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


@contextmanager
def deadline(seconds):
    def expired(signum, frame):
        raise TimeoutError("Qualification unit exceeded its registered finite deadline")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".qualification-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def inspect_build(plan, args):
    sources = k.source_identity(plan, args.upstream_source.resolve())
    build = k.check_build(plan, args.build_manifest.resolve(), args.extension.resolve(), sources)
    return sources, build


def qualify(plan, args):
    # INTERNAL supervised worker. Public entry is supervise(), including hard
    # process-group timeout and cleanup; direct/manual worker entry is refused.
    k.require_registered(plan)
    gpu_lock.establish_supervised_worker()
    gpu_lock.acquire().retain_until_process_exit()
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Qualification output already exists; retain it and select a new checkpoint path")
    if args.rows not in plan["rows"] or args.seed not in plan["seeds"]:
        raise ValueError("Unregistered qualification row count or seed")
    with deadline(plan["maximum_unit_seconds"]):
        sources, build = inspect_build(plan, args)
        proof = k.frozen_gate(plan, args.source_pin.resolve(), build, sources)
        from qualification import _run_prepared
        # A sealed in-process capability is required by the internal runtime.
        record = dict(study_id=plan["study_id"], status="running", gate_passed=False, rows=args.rows,
                      width=plan["width"], seed=args.seed, dtype=plan["dtype"], epsilon=plan["epsilon"],
                      started_utc=datetime.now(timezone.utc).isoformat(), qualification_proof=dict(proof.identity),
                      plan_sha256=k.sha((k.HERE / "plan.json").read_bytes()),
                      source_identity_sha256=k.sha(k.canonical(sources)), source_identity=sources,
                      build_manifest_sha256=build["manifest_sha256"], build_manifest=build["manifest"],
                      extension_sha256=build["extension"]["sha256"], fixtures=[],
                      candidate_call_count=0, baseline_call_count=0, performance_collection=False,
                      supervisor_closed=False,
                      runtime_stage="cpu_gates_passed_before_runtime_imports",
                      scope="Operator exact-output qualification only; no model/engine integration")
        compiled = {}
        artifact_dir = output.parent / (output.stem + "-artifacts")

        def checkpoint():
            for name, data in compiled.items():
                path = artifact_dir / name
                if not path.exists():
                    atomic(path, data)
                elif k.sha(path.read_bytes()) != k.sha(data):
                    raise ValueError("A persisted candidate binary artifact changed")
            record["compiled_artifacts"] = {name: dict(sha256=k.sha(data), path=str(artifact_dir / name))
                                            for name, data in sorted(compiled.items())}
            record["last_checkpoint_utc"] = datetime.now(timezone.utc).isoformat()
            atomic(output, k.canonical(record) + b"\n")

        checkpoint()
        try:
            _run_prepared(plan, build, proof, args.rows, args.seed, record, compiled, checkpoint=checkpoint)
            record["status"] = "qualified" if record["gate_passed"] else "numerical_rejection"
        except Exception as exc:
            record.update(status="runtime_rejection", gate_passed=False,
                          error=dict(type=type(exc).__name__, message=str(exc)))
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        checkpoint()
    print(json.dumps(dict(status=record["status"], output=str(output), gate_passed=record["gate_passed"],
                          candidate_call_count=record["candidate_call_count"], baseline_call_count=record["baseline_call_count"])))
    return 0 if record["gate_passed"] else 2 if record["status"] == "numerical_rejection" else 1


def collect_child(process, timeout):
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        return process.returncode, stdout, stderr, False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        return 1, stdout, stderr, True
    except BaseException as exc:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout, stderr = process.communicate()
        if isinstance(exc, SupervisorInterrupted):
            exc.stdout, exc.stderr = stdout, stderr
        raise


def run_supervised_process(command, timeout, *, environment, pass_fds=(), on_termination=None):
    """Shared CPU-testable lifecycle; caller holds the host lock through return."""
    with supervisor_handlers() as state:
        process = None
        try:
            # Pending signals are delivered only after process is assigned.
            # The internal worker explicitly unblocks these before runtime.
            with blocked_spawn_signals():
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           start_new_session=True, close_fds=True,
                                           pass_fds=pass_fds, env=environment)
            code, stdout, stderr, timed_out = collect_child(process, timeout)
            state["stopping"] = True
            if timed_out and on_termination is not None:
                on_termination("timeout", None)
            return code, stdout, stderr
        except SupervisorInterrupted as exc:
            if process is not None and exc.stdout is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                exc.stdout, exc.stderr = process.communicate()
            if on_termination is not None:
                on_termination("interrupted", exc.signum)
            return 128 + exc.signum, exc.stdout or b"", exc.stderr or b""


def mark_timeout(output, rows, seed):
    record = json.loads(output.read_bytes()) if output.exists() else {}
    if record:
        record["last_worker_status"] = record.get("status")
        if "finished_utc" in record:
            record["worker_finished_utc"] = record["finished_utc"]
    record.update(status="unit_timeout", gate_passed=False, performance_collection=False, rows=rows, seed=seed,
                  finished_utc=datetime.now(timezone.utc).isoformat(),
                  runtime_execution_status="unconfirmed beyond the last durable checkpoint after process-group timeout",
                  error="Retained counters cover completed calls at the checkpoint; no zero-call claim is inferred")
    atomic(output, k.canonical(record) + b"\n")


def mark_interrupted(output, rows, seed, signum):
    record = json.loads(output.read_bytes()) if output.exists() else {}
    if record:
        record["last_worker_status"] = record.get("status")
        if "finished_utc" in record:
            record["worker_finished_utc"] = record["finished_utc"]
    record.update(status="unit_interrupted", gate_passed=False, performance_collection=False, rows=rows, seed=seed,
                  finished_utc=datetime.now(timezone.utc).isoformat(), supervisor_signal=signal.Signals(signum).name,
                  runtime_execution_status="unconfirmed beyond the last durable checkpoint after supervisor interruption",
                  error="Preserved completed-call counters are checkpoint observations; no zero-call claim is inferred")
    atomic(output, k.canonical(record) + b"\n")


def close_supervisor_record(output, returncode):
    if output.exists():
        record = json.loads(output.read_bytes())
        record.update(supervisor_closed=True, supervisor_returncode=returncode,
                      supervisor_closed_utc=datetime.now(timezone.utc).isoformat())
        atomic(output, k.canonical(record) + b"\n")


def supervisor_timeout(plan):
    return plan["maximum_unit_seconds"] + plan["cleanup_grace_seconds"]


def _supervise_locked(plan, args, held):
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Qualification output already exists under the shared host GPU lock")
    command = [sys.executable, str(Path(__file__).resolve()), "_worker",
               "--upstream-source", str(args.upstream_source.resolve()), "--extension", str(args.extension.resolve()),
               "--build-manifest", str(args.build_manifest.resolve()), "--source-pin", str(args.source_pin.resolve()),
               "--rows", str(args.rows), "--seed", str(args.seed), "--output", str(output)]
    def terminated(kind, signum):
        if kind == "timeout":
            mark_timeout(output, args.rows, args.seed)
        else:
            mark_interrupted(output, args.rows, args.seed, signum)

    code, stdout, stderr = run_supervised_process(command, supervisor_timeout(plan),
                                                  environment=held.child_environment(), pass_fds=(held.fd,),
                                                  on_termination=terminated)
    close_supervisor_record(output, code)
    sys.stdout.buffer.write(stdout)
    sys.stderr.buffer.write(stderr)
    return code


def supervise(plan, args):
    k.require_registered(plan)
    with gpu_lock.acquire() as held:
        return _supervise_locked(plan, args, held)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("dryrun", help="Print draft grid and verify local literal candidate/fixture Git blobs on CPU")
    source = sub.add_parser("check-source", help="Check a locally supplied exact upstream checkout without importing Torch")
    source.add_argument("--upstream-source", type=Path, required=True)
    build = sub.add_parser("check-build", help="Check local manifest/artifact hashes on CPU; no extension load or device query")
    live = sub.add_parser("qualify", help="Requires separate registration, frozen source pin, build proof and prior native closure")
    worker = sub.add_parser("_worker", help=argparse.SUPPRESS)
    for command in (build, live, worker):
        command.add_argument("--upstream-source", type=Path, required=True)
        command.add_argument("--extension", type=Path, required=True)
        command.add_argument("--build-manifest", type=Path, required=True)
    for command in (live, worker):
        command.add_argument("--source-pin", type=Path, required=True)
        command.add_argument("--rows", type=int, required=True)
        command.add_argument("--seed", type=int, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        plan = k.load_plan()
        if args.command == "dryrun":
            sources = k.local_sources(plan)
            print(json.dumps(dict(status="draft_cpu_only" if not plan["registered"] else "registered_cpu_only",
                                  registered=plan["registered"], runtime_qualified=False, source_identity=sources,
                                  proposed_units=[dict(rows=rows, width=plan["width"], seed=seed) for rows in plan["rows"] for seed in plan["seeds"]],
                                  fixtures=list(k.FIXTURES), proposed_calls_per_backend_per_unit=16,
                                  performance_collection=False, extension_loading_executed=False), indent=2))
        elif args.command == "check-source":
            print(json.dumps(dict(status="source_consistent_cpu_only", runtime_qualified=False,
                                  source_identity=k.source_identity(plan, args.upstream_source.resolve())), indent=2))
        elif args.command == "check-build":
            sources, build = inspect_build(plan, args)
            print(json.dumps(dict(status="manifest_consistent_cpu_only", runtime_qualified=False,
                                  source_identity_sha256=k.sha(k.canonical(sources)),
                                  build_manifest_sha256=build["manifest_sha256"], extension=build["extension"]), indent=2))
        elif args.command == "_worker":
            return qualify(plan, args)
        else:
            return supervise(plan, args)
    except Exception as exc:
        print(json.dumps(dict(status="refused", type=type(exc).__name__, reason=str(exc))), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
