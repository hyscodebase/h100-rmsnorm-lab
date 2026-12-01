"""One source-gated context-ownership diagnostic; never an automatic queue."""
import argparse
from contextlib import contextmanager
import ctypes
from datetime import datetime, timezone
import errno
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import protocol as k
import gpu_lock

SUPERVISOR_SIGNALS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


def now():
    return datetime.now(timezone.utc).isoformat()


class SupervisorInterrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum
        super().__init__("Supervisor received " + signal.Signals(signum).name)


@contextmanager
def supervisor_handlers():
    previous = {number: signal.getsignal(number) for number in SUPERVISOR_SIGNALS}
    state = {'stopping': False}
    def interrupted(number, frame):
        if not state['stopping']:
            state['stopping'] = True
            raise SupervisorInterrupted(number)
    try:
        for number in SUPERVISOR_SIGNALS: signal.signal(number, interrupted)
        yield state
    finally:
        for number, handler in previous.items(): signal.signal(number, handler)


@contextmanager
def blocked_spawn_signals():
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, SUPERVISOR_SIGNALS)
    try: yield
    finally: signal.pthread_sigmask(signal.SIG_SETMASK, previous)


@contextmanager
def deadline(seconds):
    def expired(number, frame):
        raise TimeoutError("Diagnostic observer exceeded its finite deadline")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(seconds)
    try: yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.context-owner-', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        os.replace(temporary, path)
        fd = os.open(path.parent, os.O_RDONLY)
        try: os.fsync(fd)
        finally: os.close(fd)
    finally:
        if temporary is not None: temporary.unlink(missing_ok=True)


def enable_subreaper():
    """A surviving Linux supervisor adopts/reaps descendants of a dead observer."""
    if sys.platform != 'linux': return False  # Portable CPU tests; GPU worker itself requires Linux.
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        number = ctypes.get_errno()
        raise OSError(number, 'Cannot establish diagnostic child subreaper')
    return True


def group_exists(pgid):
    try: os.killpg(pgid, 0);return True
    except ProcessLookupError: return False


def reap_group_children(pgid):
    reaped = []
    while True:
        try: pid, status = os.waitpid(-pgid, os.WNOHANG)
        except ChildProcessError: break
        except OSError as exc:
            if exc.errno == errno.ECHILD: break
            raise
        if pid == 0: break
        reaped.append(dict(pid=pid, wait_status=status))
    return reaped


def cleanup_group(pgid, grace):
    """Kill and reap the observer group before releasing the public host lock."""
    reaped = reap_group_children(pgid)
    remaining = group_exists(pgid)
    if remaining:
        try: os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError: pass
    until = time.monotonic() + grace
    while True:
        reaped.extend(reap_group_children(pgid))
        if not group_exists(pgid):
            return dict(group_empty=True, adopted_children_reaped=reaped,
                        descendants_present_after_observer_exit=bool(remaining or reaped))
        if time.monotonic() >= until:
            raise TimeoutError('Cannot prove the observer group empty after bounded cleanup; closure remains uncertain')
        time.sleep(.01)


def run_supervised_process(command, seconds, *, environment, pass_fds=(), cleanup_grace=30):
    """Hold caller's lock across observer exit and all group cleanup/reaping."""
    with supervisor_handlers() as state:
        process, interruption, timed_out = None, None, False
        stdout = stderr = b''
        try:
            with blocked_spawn_signals():
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    close_fds=True, pass_fds=pass_fds, start_new_session=True, env=environment)
            stdout, stderr = process.communicate(timeout=seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
        except SupervisorInterrupted as exc:
            interruption = exc.signum
        except BaseException:
            if process is not None:
                until = time.monotonic()+cleanup_grace
                try: os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError: pass
                process.communicate(timeout=max(.001,until-time.monotonic()))
                cleanup_group(process.pid,max(0,until-time.monotonic()))
            raise
        state['stopping'] = True
        if process is None: raise RuntimeError('Observer was not created')
        until = time.monotonic()+cleanup_grace
        if timed_out or interruption is not None:
            try: os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError: pass
            stdout, stderr = process.communicate(timeout=max(.001,until-time.monotonic()))
        cleanup = cleanup_group(process.pid,max(0,until-time.monotonic()))
        cleanup.update(timed_out=timed_out, supervisor_signal=signal.Signals(interruption).name if interruption else None)
        code = 128+interruption if interruption else 1 if timed_out else process.returncode
        return code, stdout, stderr, cleanup


def runtime_outcome_code(record):
    if record.get('status') == 'qualified' and record.get('gate_passed') is True: return 0
    if (record.get('status') == 'inconclusive' and record.get('gate_passed') is False
            and isinstance(record.get('inconclusive_reason'), str) and record['inconclusive_reason']): return 3
    raise ValueError('Diagnostic runtime must close qualified or named inconclusive evidence')


def qualify(plan, args):
    # INTERNAL observer. Manual entry is refused before NVML/Torch/CUDA imports.
    k.require_registered(plan)
    gpu_lock.establish_supervised_worker()
    gpu_lock.acquire().retain_until_process_exit()
    output = Path(args.output).resolve()
    if output.exists(): raise ValueError('Existing diagnostic output is retained; no automatic retry')
    with deadline(plan['maximum_unit_seconds']):
        prepared = k.prepare(plan, args)
        proof = k.require_prepared(prepared, plan)
        record = dict(schema_version=1,study_id=plan['study_id'],status='running',gate_passed=False,public_proof=proof,
            plan_sha256=k.sha((Path(__file__).parent/'plan.json').read_bytes()),contexts=[],artifacts={},
            observer_pid=os.getpid(),started_utc=now(),supervisor_closed=False,
            runtime_stage='cpu_gates_passed_before_observer_import')
        def checkpoint():
            record['last_checkpoint_utc'] = now()
            atomic(output,k.canonical(record)+b'\n')
        checkpoint()
        try:
            from runtime import run_prepared
            run_prepared(plan,prepared,args,record,checkpoint)
            runtime_outcome_code(record)
        except Exception as exc:
            record.update(status='runtime_rejection',gate_passed=False,failure_reason=type(exc).__name__+': '+str(exc),
                          error=dict(type=type(exc).__name__,message=str(exc)))
        record['finished_utc'] = now();checkpoint()
    print(json.dumps(dict(status=record['status'],output=str(output),gate_passed=record['gate_passed'])))
    return 1 if record['status'] == 'runtime_rejection' else runtime_outcome_code(record)


def _supervise_locked(plan, args, held):
    output = Path(args.output).resolve()
    if output.exists(): raise ValueError('Diagnostic output already exists under the shared lock; no retry')
    subreaper = enable_subreaper()
    started = now()
    command = [sys.executable,str(Path(__file__).resolve()),'_worker','--source-pin',str(Path(args.source_pin).resolve()),'--output',str(output)]
    try:
        code, stdout, stderr, cleanup = run_supervised_process(command,plan['maximum_unit_seconds'],
            environment=held.child_environment(),pass_fds=(held.fd,),cleanup_grace=plan['cleanup_grace_seconds'])
    except BaseException as exc:
        if output.exists():
            record = json.loads(output.read_bytes())
            record.update(supervisor_closed=False,gate_passed=False,cleanup_unconfirmed=True,
                error=dict(type=type(exc).__name__,message=str(exc)),
                runtime_execution_status='Unconfirmed beyond durable checkpoint; no zero-GPU-call claim')
            atomic(output,k.canonical(record)+b'\n')
        raise
    had_checkpoint = output.exists()
    record = json.loads(output.read_bytes()) if had_checkpoint else dict(schema_version=1,study_id=plan['study_id'],status='runtime_rejection',
        gate_passed=False,contexts=[],artifacts={},started_utc=started,finished_utc=now(),
        failure_reason='Observer exited before a verified checkpoint',
        runtime_execution_status='Observer exited before its first verified checkpoint; no zero-GPU-call claim')
    if not had_checkpoint: code = 1
    record['supervisor_cleanup'] = dict(subreaper_enabled=subreaper,**cleanup)
    if cleanup['timed_out'] or cleanup['supervisor_signal']:
        record.update(last_worker_status=record.get('status'),status='unit_timeout' if cleanup['timed_out'] else 'unit_interrupted',
            gate_passed=False,finished_utc=now(),runtime_execution_status='Unconfirmed beyond last checkpoint; no zero-GPU-call claim')
    elif cleanup['descendants_present_after_observer_exit']:
        record.update(last_worker_status=record.get('status'),status='lifecycle_rejection',gate_passed=False,
            finished_utc=now(),failure_reason='Observer exited without proving every CUDA child reaped',
            error='Observer exited without proving every CUDA child reaped')
        code = 1
    elif code in (0,3):
        try:
            if runtime_outcome_code(record) != code: raise ValueError('Worker outcome/returncode differs')
        except ValueError as exc:
            record.update(last_worker_status=record.get('status'),status='runtime_rejection',gate_passed=False,
                failure_reason=str(exc),finished_utc=now())
            code = 1
    record.update(supervisor_closed=True,supervisor_returncode=code,supervisor_closed_utc=now())
    if code == 0:
        try:k.validate_completed_record(plan,record)
        except (ValueError,KeyError,TypeError) as exc:
            record.update(last_worker_status=record.get('status'),status='runtime_rejection',gate_passed=False,
                failure_reason='Closed diagnostic validation failed: '+str(exc),supervisor_returncode=1)
            code=1
    atomic(output,k.canonical(record)+b'\n')
    sys.stdout.buffer.write(stdout);sys.stderr.buffer.write(stderr)
    return code


def supervise(plan, args):
    k.require_registered(plan)
    with gpu_lock.acquire() as held: return _supervise_locked(plan,args,held)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('dryrun')
    for name in ('qualify','_worker'):
        command = sub.add_parser(name,help=argparse.SUPPRESS if name == '_worker' else 'One finite public diagnostic')
        command.add_argument('--source-pin',type=Path,required=True)
        command.add_argument('--output',type=Path,required=True)
    args = parser.parse_args(argv)
    try:
        plan = k.load_plan()
        if args.command == 'dryrun':
            print(json.dumps(dict(study_id=plan['study_id'],registered=plan['registered'],cpu_only=True,
                contexts=3,automatic_queue=False,nvml_queried=False,cuda_imported=False),sort_keys=True));return 0
        k.require_registered(plan)
        return qualify(plan,args) if args.command == '_worker' else supervise(plan,args)
    except Exception as exc:
        print(json.dumps(dict(status='refused',type=type(exc).__name__,reason=str(exc))),file=sys.stderr);return 1


if __name__ == '__main__':
    raise SystemExit(main())
