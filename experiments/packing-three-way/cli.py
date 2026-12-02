"""One-unit H100 runner with a public, bounded supervisor."""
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

import design
import gpu_lock

SUPERVISOR_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


class SupervisorInterrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum
        self.stdout = self.stderr = None
        super().__init__("Supervisor received " + signal.Signals(signum).name)


@contextmanager
def supervisor_handlers():
    previous = {number: signal.getsignal(number) for number in SUPERVISOR_SIGNALS}
    stopping = {"value": False}

    def interrupted(number, frame):
        if not stopping["value"]:
            stopping["value"] = True
            raise SupervisorInterrupted(number)

    try:
        for number in SUPERVISOR_SIGNALS:
            signal.signal(number, interrupted)
        yield stopping
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


@contextmanager
def blocked_spawn_signals():
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, SUPERVISOR_SIGNALS)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


@contextmanager
def deadline(seconds):
    def expired(number, frame):
        raise TimeoutError("Unit exceeded its registered finite deadline")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".threeway-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def unit_args(plan, args):
    if args.mode == "pilot":
        if args.seed != plan["pilot"]["seed"] or args.pool is not None or args.timing_pin is not None:
            raise ValueError("Pilot requires seed 8500, no pool and no timing pin")
    elif args.mode == "timing":
        if args.seed not in plan["timing"]["seeds"] or args.pool not in POOLS:
            raise ValueError("Timing requires a registered seed and pool")
        if args.timing_pin is None or not args.timing_pin.is_file():
            raise ValueError("Timing requires the published positive-pilot TIMING_PIN")
    else:
        raise ValueError("Unknown execution mode")
    output = args.output
    if not output.is_absolute() or output.exists() or output.is_symlink():
        raise ValueError("Output must be a new absolute path; existing checkpoints are preserved")


POOLS = (1, 64, 1152)


def worker(plan, args):
    design.require_executable(plan)
    gpu_lock.establish_supervised_worker()
    held = gpu_lock.acquire().retain_until_process_exit()
    output = args.output.resolve()
    unit_args(plan, args)
    with deadline(plan["lifecycle"]["maximum_unit_seconds"]):
        import preparation
        prepared = preparation.prepare(plan, args, root=Path(__file__).resolve().parents[2])
        public_proof = preparation.require_prepared(prepared, plan)
        record = dict(study_id=plan["study_id"], status="running", gate_passed=False,
                      mode=args.mode, pool=args.pool, seed=args.seed,
                      started_utc=datetime.now(timezone.utc).isoformat(),
                      finished_utc=None, supervisor_closed=False,
                      public_proof=dict(public_proof), plan_sha256=prepared.plan_sha256,
                      source_pin_sha256=prepared.source_pin_sha256,
                      timing_pin_sha256=prepared.timing_pin_sha256,
                      performance_collection=args.mode == "timing", periods=[],
                      pilot_conditions=[], compiled_artifacts={})
        compiled = {}
        artifact_dir = output.parent / (output.stem + "-artifacts")

        def checkpoint():
            for name, data in compiled.items():
                if Path(name).name != name or name in ("", ".", "..") or "\\" in name:
                    raise ValueError("Compiled artifact names must be safe basenames")
                if not isinstance(data, bytes):
                    raise ValueError("Compiled artifacts must retain actual bytes")
                path = artifact_dir / name
                if not path.exists():
                    atomic(path, data)
                elif path.is_symlink() or hashlib(path.read_bytes()) != hashlib(data):
                    raise ValueError("A retained compiled artifact changed")
            record["compiled_artifacts"] = {
                name: dict(path=str(artifact_dir / name), sha256=hashlib(data))
                for name, data in sorted(compiled.items())
            }
            record["last_checkpoint_utc"] = datetime.now(timezone.utc).isoformat()
            atomic(output, json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n")

        checkpoint()
        try:
            from runtime import run_prepared
            run_prepared(plan, prepared, args, record, compiled, checkpoint)
            wanted = "qualified" if args.mode == "pilot" else "measured"
            if record.get("status") not in (wanted, "numerical_rejection"):
                raise ValueError("Runtime did not close the unit with a supported outcome")
            if record.get("status") == wanted and record.get("gate_passed") is not True:
                raise ValueError("Successful unit lacks the numerical gate")
        except Exception as exc:
            record.update(status="runtime_rejection", gate_passed=False,
                          error=dict(type=type(exc).__name__, message=str(exc)[:1000]))
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        checkpoint()
    del held
    print(json.dumps(dict(status=record["status"], mode=args.mode, pool=args.pool,
                          seed=args.seed, output=str(output), gate_passed=record["gate_passed"])))
    return 0 if record["status"] in ("qualified", "measured") else 2


def hashlib(data):
    import hashlib as module
    return module.sha256(data).hexdigest()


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
    except BaseException:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.communicate()
        raise


def run_supervised(command, timeout, held):
    with supervisor_handlers() as state:
        child = None
        try:
            with blocked_spawn_signals():
                child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         start_new_session=True, close_fds=True,
                                         pass_fds=(held.fd,), env=held.child_environment())
            code, stdout, stderr, timed_out = collect_child(child, timeout)
            state["value"] = True
            return code, stdout, stderr, timed_out
        except SupervisorInterrupted as exc:
            if child is not None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                exc.stdout, exc.stderr = child.communicate()
            return 128 + exc.signum, exc.stdout or b"", exc.stderr or b"", False


def closed_record(path, returncode, mode, pool, seed, *, interrupted=False, timed_out=False):
    path = Path(path)
    record = json.loads(path.read_bytes()) if path.exists() else {}
    if interrupted or timed_out:
        record.update(status="unit_interrupted" if interrupted else "unit_timeout",
                      gate_passed=False, last_worker_status=record.get("status"),
                      runtime_execution_status="unconfirmed beyond the last durable checkpoint",
                      error="Partial execution is preserved; the unit is never automatically retried")
    record.update(mode=mode, pool=pool, seed=seed, supervisor_closed=True,
                  supervisor_returncode=returncode,
                  supervisor_closed_utc=datetime.now(timezone.utc).isoformat())
    atomic(path, json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n")


def supervise(plan, args):
    design.require_executable(plan)
    unit_args(plan, args)
    held = gpu_lock.acquire()
    try:
        command = [sys.executable, str(Path(__file__).resolve()), "_worker",
                   "--mode", args.mode, "--seed", str(args.seed), "--output", str(args.output.resolve()),
                   "--extension", str(args.extension.resolve())]
        if args.pool is not None:
            command += ["--pool", str(args.pool)]
        if args.timing_pin is not None:
            command += ["--timing-pin", str(args.timing_pin.resolve())]
        limit = plan["lifecycle"]["maximum_unit_seconds"] + plan["lifecycle"]["cleanup_grace_seconds"]
        code, stdout, stderr, timed_out = run_supervised(command, limit, held)
        path = args.output.resolve()
        closed_record(path, code, args.mode, args.pool, args.seed,
                      interrupted=code in (128 + signal.SIGTERM, 128 + signal.SIGHUP, 128 + signal.SIGINT),
                      timed_out=timed_out)
        sys.stdout.buffer.write(stdout)
        sys.stderr.buffer.write(stderr)
        return code
    finally:
        held.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("dryrun", help="Show registered design without touching the GPU")
    for name in ("qualify", "_worker"):
        command = sub.add_parser(name, help=argparse.SUPPRESS if name == "_worker" else "Run one bounded unit")
        command.add_argument("--mode", choices=("pilot", "timing"), required=True)
        command.add_argument("--pool", type=int)
        command.add_argument("--seed", type=int, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--extension", type=Path, required=True)
        command.add_argument("--timing-pin", type=Path)
    args = parser.parse_args(argv)
    try:
        plan = design.load()
        if args.command == "dryrun":
            print(json.dumps(dict(status="design_only" if not plan["registered"] else "registered",
                                  registered=plan["registered"], study_id=plan["study_id"],
                                  pilot_seed=plan["pilot"]["seed"], timing_seeds=plan["timing"]["seeds"],
                                  pools=plan["workload"]["pools"], gpu_queried=False), indent=2))
            return 0
        design.require_executable(plan)
        unit_args(plan, args)
        if args.command == "_worker":
            return worker(plan, args)
        return supervise(plan, args)
    except Exception as exc:
        print(json.dumps(dict(status="refused", type=type(exc).__name__, reason=str(exc)),
                         sort_keys=True), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
