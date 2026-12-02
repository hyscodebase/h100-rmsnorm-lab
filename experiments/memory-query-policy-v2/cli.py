"""CPU-only pipeline planning and a source-pinned supervised GPU entry."""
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

import protocol as k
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


def unit_args(plan, args):
    if args.mode in ("pilot", "sampler-native"):
        if args.pool is not None or args.seed != plan["pilot"]["seed"] or args.timing_pin is not None:
            raise ValueError("Pilot requires pool/timing-pin omitted and the registered pilot seed")
    elif args.mode == "timing":
        if args.pool not in plan["tensor"]["pool_sizes"] or args.seed not in plan["timing"]["heldout_seeds"]:
            raise ValueError("Unregistered timing pool/seed")
        if args.timing_pin is None or not args.timing_pin.is_file():
            raise ValueError("Held-out timing requires a reviewed immutable TIMING_PIN")
    else:
        raise ValueError("Unregistered pipeline mode")


def qualify(plan, args):
    # INTERNAL worker. Only public supervise() owns the full hard-stop lifecycle.
    k.require_registered(plan)
    gpu_lock.establish_supervised_worker()
    gpu_lock.acquire().retain_until_process_exit()
    output = args.output.resolve()
    if output.exists():
        raise ValueError("Pipeline output already exists; preserve its checkpoint")
    unit_args(plan, args)
    with deadline(plan["maximum_unit_seconds"]):
        prepared = k.prepare(plan, args)
        identity = k.require_prepared(prepared, plan)
        record = dict(study_id=plan["study_id"], status="running", gate_passed=False, worker_pid=os.getpid(),
                      mode=args.mode, pool=args.pool, seed=args.seed,
                      started_utc=datetime.now(timezone.utc).isoformat(),
                      public_proof=identity, plan_sha256=k.sha(k.PLAN_PATH.read_bytes()),
                      periods=[], samples=[], compiled_artifacts={}, supervisor_closed=False,
                      performance_collection=args.mode == "timing",
                      runtime_stage="cpu_gates_passed_before_runtime_imports",
                      scope=plan["scope"])
        compiled = {}
        artifact_dir = output.parent / (output.stem + "-artifacts")

        def checkpoint():
            for name, data in compiled.items():
                if Path(name).name != name or name in ("", ".", "..") or "\\" in name:
                    raise ValueError("Compiled artifact names must be safe basenames")
                if not isinstance(data, bytes):
                    raise ValueError("Compiled artifacts must preserve actual bytes")
                path = artifact_dir / name
                if not path.exists():
                    atomic(path, data)
                elif path.is_symlink() or k.sha(path.read_bytes()) != k.sha(data):
                    raise ValueError("A persisted compiled artifact changed")
            record["compiled_artifacts"] = {name: dict(sha256=k.sha(data), path=str(artifact_dir / name))
                                            for name, data in sorted(compiled.items())}
            record["last_checkpoint_utc"] = datetime.now(timezone.utc).isoformat()
            atomic(output, k.canonical(record) + b"\n")

        checkpoint()
        try:
            if args.mode=='sampler-native':
                from native_qualification import run
                run(plan,prepared,args,record,compiled,checkpoint)
                wanted='sampler_qualified'
            else:
                from runtime import run_prepared
                run_prepared(plan, prepared, args, record, compiled, checkpoint)
                wanted = "qualified" if args.mode == "pilot" else "measured"
            if record.get("status") not in (wanted, "numerical_rejection", "sampler_rejection"):
                raise ValueError("Runtime did not close the registered unit with a supported outcome")
            if record.get("status") == wanted and record.get("gate_passed") is not True:
                raise ValueError("Successful runtime outcome lacks the numerical gate")
            if record.get("status") == "numerical_rejection" and (
                    record.get("gate_passed") is not False or not record.get("rejection_stage")):
                raise ValueError("Numerical rejection lacks a failed gate and named stage")
        except Exception as exc:
            record.update(status="runtime_rejection", gate_passed=False,
                          error=dict(type=type(exc).__name__, message=str(exc)))
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        checkpoint()
    print(json.dumps(dict(status=record["status"], output=str(output), gate_passed=record["gate_passed"],
                          mode=args.mode, pool=args.pool, seed=args.seed)))
    return 0 if record["status"] in ("qualified", "measured") else 2 if record["status"] == "numerical_rejection" else 1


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


def mark_timeout(output, mode, pool, seed):
    record = json.loads(output.read_bytes()) if output.exists() else {}
    if record:
        record["last_worker_status"] = record.get("status")
        if "finished_utc" in record:
            record["worker_finished_utc"] = record["finished_utc"]
    record.update(status="unit_timeout", gate_passed=False, performance_collection=mode == "timing", mode=mode, pool=pool, seed=seed,
                  finished_utc=datetime.now(timezone.utc).isoformat(),
                  runtime_execution_status="unconfirmed beyond the last durable checkpoint after process-group timeout",
                  error="Retained counters cover completed calls at the checkpoint; no zero-call claim is inferred")
    atomic(output, k.canonical(record) + b"\n")


def mark_interrupted(output, mode, pool, seed, signum):
    record = json.loads(output.read_bytes()) if output.exists() else {}
    if record:
        record["last_worker_status"] = record.get("status")
        if "finished_utc" in record:
            record["worker_finished_utc"] = record["finished_utc"]
    record.update(status="unit_interrupted", gate_passed=False, performance_collection=mode == "timing", mode=mode, pool=pool, seed=seed,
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
    command = [sys.executable, str(Path(__file__).resolve()), "_worker"]
    for name in ("upstream_source", "extension", "build_manifest", "source_pin", "pipeline_pin", "ablation_summary", "matched_audit"):
        command.extend(["--" + name.replace("_", "-"), str(getattr(args, name).resolve())])
    command.extend(["--mode", args.mode, "--seed", str(args.seed), "--output", str(output)])
    if args.pool is not None:
        command.extend(["--pool", str(args.pool)])
    if args.timing_pin is not None:
        command.extend(["--timing-pin", str(args.timing_pin.resolve())])
    def terminated(kind, signum):
        if kind == "timeout":
            mark_timeout(output, args.mode, args.pool, args.seed)
        else:
            mark_interrupted(output, args.mode, args.pool, args.seed, signum)

    if args.mode=='sampler-native':
        from lifecycle_fixture import monitor_owned_worker
        with supervisor_handlers() as state:
            with blocked_spawn_signals():
                process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                    start_new_session=True,close_fds=True,pass_fds=(held.fd,),env=held.child_environment())
            try:
                code,stdout,stderr=monitor_owned_worker(process,output,supervisor_timeout(plan),
                    k.sha(Path(args.pipeline_pin).read_bytes()),atomic)
            except SupervisorInterrupted as exc:
                terminated('interrupted',exc.signum)
                code,stdout,stderr=128+exc.signum,exc.stdout or b'',exc.stderr or b''
            except TimeoutError as exc:
                terminated('timeout',None)
                code,stdout,stderr=1,b'',str(exc).encode()
            state['stopping']=True
    else:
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
    sub.add_parser("dryrun", help="Print registered design only; no state, runtime, SSH or GPU operation")
    public = sub.add_parser("qualify", help="Public bounded supervisor; requires reviewed protocol/pins")
    worker = sub.add_parser("_worker", help=argparse.SUPPRESS)
    for command in (public, worker):
        for name in ("upstream-source", "extension", "build-manifest", "source-pin", "pipeline-pin", "ablation-summary", "matched-audit"):
            command.add_argument("--" + name, type=Path, required=True)
        command.add_argument("--timing-pin", type=Path)
        command.add_argument("--mode", choices=("pilot", "timing", "sampler-native"), required=True)
        command.add_argument("--pool", type=int)
        command.add_argument("--seed", type=int, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        plan = k.load_plan()
        if args.command == "dryrun":
            print(json.dumps(dict(status="cpu_only_design", registered=plan["registered"],
                                  pilot_seed=plan["pilot"]["seed"],
                                  heldout_seeds=plan["timing"]["heldout_seeds"],
                                  planned_timing_units=plan["timing"]["units"],
                                  extension_loaded=False, gpu_queried=False), indent=2))
            return 0
        k.require_registered(plan)
        unit_args(plan, args)
        if args.command == "_worker":
            return qualify(plan, args)
        return supervise(plan, args)
    except Exception as exc:
        print(json.dumps(dict(status="refused", type=type(exc).__name__, reason=str(exc))), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
