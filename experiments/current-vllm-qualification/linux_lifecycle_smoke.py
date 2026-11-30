"""Linux-only CPU probe of the real parent-death guard, never live qualification.

Run only after the native 16/4 campaign closes and is reviewed. This script does
not import Torch/Triton, load extensions, query a device, build or install.
The CPU supervisor deliberately carries an argv marker ending in cli.py qualify
so the unchanged real /proc parent-command check can be exercised. The marker
does not execute cli.py and does not register or invoke a qualification.
"""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import select
import signal
import subprocess
import sys
import tempfile
import time

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCRIPT = Path(__file__).resolve()
CLI_MARKER = HERE / "cli.py"
WAIT_SECONDS = 8
CHILD_ALARM_SECONDS = 10
PROBE_ENV = "CURRENT_VLLM_CPU_LIFECYCLE_PROBE"
TOP_PID_ENV = "CURRENT_VLLM_CPU_PROBE_TOP_PID"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def stamp():
    return datetime.now(timezone.utc).isoformat()


def no_gpu_imports():
    return "torch" not in sys.modules and "triton" not in sys.modules


def prctl(option, argument):
    library = ctypes.CDLL(None, use_errno=True)
    library.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    library.prctl.restype = ctypes.c_int
    if library.prctl(option, argument, 0, 0, 0) != 0:
        error = ctypes.get_errno()
        raise OSError(error, "Linux lifecycle prctl failed: " + os.strerror(error))


def subreaper_state():
    value = ctypes.c_int()
    prctl(37, ctypes.addressof(value))  # PR_GET_CHILD_SUBREAPER
    return value.value


def send(fd, value):
    data = (json.dumps(value, sort_keys=True) + "\n").encode()
    if len(data) >= 4096:
        raise ValueError("CPU probe report exceeds its atomic pipe-write bound")
    if os.write(fd, data) != len(data):
        raise RuntimeError("Short CPU probe report write")


def wait_status(pid, raw):
    return dict(pid=pid, raw_wait_status=raw, exited=os.WIFEXITED(raw),
                exit_code=os.WEXITSTATUS(raw) if os.WIFEXITED(raw) else None,
                signaled=os.WIFSIGNALED(raw), signal=os.WTERMSIG(raw) if os.WIFSIGNALED(raw) else None)


class Reports:
    def __init__(self, fd, live, messages):
        self.fd, self.live, self.messages = fd, live, messages
        self.buffer = b""

    def event(self, wanted):
        until = time.monotonic() + WAIT_SECONDS
        while True:
            if b"\n" not in self.buffer:
                remaining = until - time.monotonic()
                if remaining <= 0 or not select.select([self.fd], [], [], remaining)[0]:
                    raise TimeoutError("CPU probe report deadline while waiting for " + wanted)
                chunk = os.read(self.fd, 65536)
                if not chunk:
                    raise RuntimeError("CPU probe pipe closed before " + wanted)
                self.buffer += chunk
                continue
            line, self.buffer = self.buffer.split(b"\n", 1)
            value = json.loads(line)
            self.messages.append(value)
            worker = value.get("worker_pid")
            if isinstance(worker, int) and worker > 1:
                self.live.add(worker)
            if value.get("kind") == "error":
                raise RuntimeError("CPU probe child failed: " + value.get("message", "unknown"))
            if value.get("kind") == wanted:
                return value


class Probes:
    def __init__(self, result):
        self.result = result
        self.live = set()
        self.processes = {}

    def reaped(self, pid, raw):
        self.live.discard(pid)
        if pid in self.processes:
            self.processes[pid].returncode = os.waitstatus_to_exitcode(raw)
        return wait_status(pid, raw)

    def wait(self, pid):
        until = time.monotonic() + WAIT_SECONDS
        while time.monotonic() < until:
            try:
                actual, raw = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                actual = 0  # Subreaper adoption may not have completed yet.
            if actual:
                return self.reaped(actual, raw)
            time.sleep(.01)
        raise TimeoutError("CPU probe child did not terminate within its finite wait: " + str(pid))

    def launch(self, report_fd, block_fd, barrier_fd, case):
        command = [sys.executable, str(SCRIPT), "--_role", "supervisor", "--_case", case,
                   "--_report-fd", str(report_fd), "--_block-fd", str(block_fd),
                   "--_barrier-fd", str(barrier_fd), str(CLI_MARKER), "qualify"]
        environment = {**os.environ, PROBE_ENV: "1", TOP_PID_ENV: str(os.getpid()), "PYTHONDONTWRITEBYTECODE": "1"}
        process = subprocess.Popen(command, env=environment, close_fds=True,
                                   pass_fds=(report_fd, block_fd, barrier_fd), start_new_session=True,
                                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.live.add(process.pid)
        self.processes[process.pid] = process
        return process

    def cleanup(self):
        """Kill only this standalone probe's groups/direct or adopted children."""
        statuses = []
        until = time.monotonic() + WAIT_SECONDS
        while time.monotonic() < until:
            children_file = Path(f"/proc/{os.getpid()}/task/{os.getpid()}/children")
            children = {int(value) for value in children_file.read_text().split()}
            self.live.update(children)
            for pid in tuple(self.live):
                try:
                    group = os.getpgid(pid)
                    if group != os.getpgrp():
                        os.killpg(group, signal.SIGKILL)
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            while True:
                try:
                    pid, raw = os.waitpid(-1, os.WNOHANG)
                except ChildProcessError:
                    self.live.clear()
                    return dict(complete=True, wait_statuses=statuses, remaining_pids=[])
                if pid == 0:
                    break
                statuses.append(self.reaped(pid, raw))
            if not self.live and not children:
                return dict(complete=True, wait_statuses=statuses, remaining_pids=[])
            time.sleep(.01)
        return dict(complete=False, wait_statuses=statuses, remaining_pids=sorted(self.live))

    def case(self, name):
        import gpu_lock
        result = dict(case=name, status="running", messages=[], explicit_worker_signal_before_observed_wait=False)
        self.result["cases"].append(result)
        report_r, report_w = os.pipe()
        block_r, block_w = os.pipe()
        barrier_r, barrier_w = os.pipe()
        descriptors = (report_r, report_w, block_r, block_w, barrier_r, barrier_w)
        try:
            parent = self.launch(report_w, block_r, barrier_r, name)
            result["supervisor_pid"] = parent.pid
            os.close(report_w)
            descriptors = tuple(fd for fd in descriptors if fd != report_w)
            reports = Reports(report_r, self.live, result["messages"])
            event = reports.event("guard_armed" if name == "parent_death" else "before_arm_barrier")
            worker = event["worker_pid"]
            result["worker_pid"] = worker
            if (event["expected_parent_pid"] != parent.pid or event["actual_parent_pid"] != parent.pid
                    or event["no_gpu_imports"] is not True):
                raise ValueError("CPU worker did not identify the actual probe supervisor")
            os.kill(parent.pid, signal.SIGKILL)  # The only pre-observation test signal targets the parent PID.
            parent_status = self.wait(parent.pid)
            result["supervisor_wait"] = parent_status
            if parent_status["signal"] != signal.SIGKILL:
                raise ValueError("Probe supervisor was not observed terminated by SIGKILL")
            if name == "before_arm_parent_exit":
                os.write(barrier_w, b"go")
                refused = reports.event("parent_mismatch_refused")
                result["refusal"] = refused
                if (refused["actual_parent_pid"] != os.getpid() or refused["actual_parent_pid"] == parent.pid
                        or refused["guard_armed"] is not False or not refused["no_gpu_imports"]):
                    raise ValueError("Actual pre-arm PPID mismatch was not refused")
            worker_status = self.wait(worker)
            result["worker_wait"] = worker_status
            if name == "parent_death" and worker_status["signal"] != signal.SIGKILL:
                raise ValueError("Armed CPU worker did not receive actual SIGKILL after parent death")
            if name == "before_arm_parent_exit" and worker_status["exit_code"] != 23:
                raise ValueError("Pre-arm race worker did not exit with its explicit refusal code")
            with gpu_lock.acquire() as held:
                result["private_lock_released"] = True
                result["private_lock_path"] = str(held.path)
            result["status"] = "passed"
        except Exception as exc:
            result.update(status="failed", error=dict(type=type(exc).__name__, message=str(exc)))
        finally:
            result["cleanup"] = self.cleanup()
            if not result["cleanup"]["complete"]:
                result["status"] = "failed"
            for fd in descriptors:
                try:
                    os.close(fd)
                except OSError:
                    pass
        return result


def internal(args):
    import gpu_lock
    if sys.platform != "linux" or os.environ.get(PROBE_ENV) != "1":
        raise ValueError("Internal CPU probe roles require their Linux top-probe environment")
    signal.alarm(CHILD_ALARM_SECONDS)
    if args._role == "supervisor":
        if args.marker != [str(CLI_MARKER), "qualify"]:
            raise ValueError("CPU probe requires the explicit non-live qualification argv marker")
        expected_top = int(os.environ[TOP_PID_ENV])
        if os.getppid() != expected_top:
            raise ValueError("CPU probe supervisor lost its top-probe parent")
        prctl(1, signal.SIGKILL)
        if os.getppid() != expected_top:
            raise ValueError("Top-probe parent exited while its CPU supervisor armed protection")
        with gpu_lock.acquire() as held:
            role = "guard_worker" if args._case == "parent_death" else "race_worker"
            command = [sys.executable, str(SCRIPT), "--_role", role, "--_report-fd", str(args._report_fd),
                       "--_block-fd", str(args._block_fd), "--_barrier-fd", str(args._barrier_fd)]
            worker = subprocess.Popen(command, env=held.child_environment(), close_fds=True,
                                      pass_fds=(held.fd, args._report_fd, args._block_fd, args._barrier_fd),
                                      start_new_session=True, stdin=subprocess.DEVNULL,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            send(args._report_fd, dict(kind="launched", worker_pid=worker.pid, supervisor_pid=os.getpid(),
                                       cpu_probe_not_live_qualification=True))
            worker.wait(timeout=WAIT_SECONDS)
            raise RuntimeError("CPU supervisor unexpectedly survived a completed worker")
    expected = int(os.environ[gpu_lock.SUPERVISOR_PID])
    if args._role == "race_worker":
        send(args._report_fd, dict(kind="before_arm_barrier", worker_pid=os.getpid(), expected_parent_pid=expected,
                                   actual_parent_pid=os.getppid(),
                                   no_gpu_imports=no_gpu_imports()))
        if not os.read(args._barrier_fd, 2):
            raise RuntimeError("Pre-arm race barrier closed without release")
        try:
            gpu_lock.establish_supervised_worker()
        except ValueError as exc:
            if os.getppid() == expected or "parent differs" not in str(exc):
                raise
            send(args._report_fd, dict(kind="parent_mismatch_refused", worker_pid=os.getpid(),
                                       expected_parent_pid=expected, actual_parent_pid=os.getppid(),
                                       guard_armed=gpu_lock._GUARDED_PID is not None,
                                       no_gpu_imports=no_gpu_imports(), reason=str(exc)))
            return 23
        raise RuntimeError("Before-arm parent exit unexpectedly entered the guarded path")
    gpu_lock.establish_supervised_worker()
    gpu_lock.acquire().retain_until_process_exit()
    gpu_lock.assert_supervised_worker()
    gpu_lock.assert_retained_for_runtime()
    send(args._report_fd, dict(kind="guard_armed", worker_pid=os.getpid(), expected_parent_pid=expected,
                               actual_parent_pid=os.getppid(), no_gpu_imports=no_gpu_imports(),
                               cpu_probe_not_live_qualification=True))
    os.read(args._block_fd, 1)
    raise RuntimeError("Armed worker barrier unexpectedly returned before its parent-death signal")


def write_result(path, result):
    encode = lambda: (json.dumps(result, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    data = encode()
    staged = None
    try:
        if path is not None:
            path = path.resolve()
            if path.exists():
                raise FileExistsError("Retain the existing lifecycle artifact and choose a new output path")
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".linux-lifecycle-", delete=False) as stream:
                staged = Path(stream.name)
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(staged, path)  # Atomic publication without overwriting another probe's artifact.
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    except Exception as exc:
        result.update(status="failed", output_error=dict(type=type(exc).__name__, message=str(exc)))
        data = encode()
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    sys.stdout.buffer.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-summary", type=Path, default=ROOT / "results/wait-replay-factorial/summary.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--_role", choices=("top", "supervisor", "guard_worker", "race_worker"), default="top", help=argparse.SUPPRESS)
    parser.add_argument("--_case", choices=("parent_death", "before_arm_parent_exit"), help=argparse.SUPPRESS)
    for name in ("report-fd", "block-fd", "barrier-fd"):
        parser.add_argument("--_" + name, type=int, help=argparse.SUPPRESS)
    parser.add_argument("marker", nargs="*", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args._role != "top":
        try:
            return internal(args)
        except Exception as exc:
            if args._report_fd is not None:
                send(args._report_fd, dict(kind="error", worker_pid=os.getpid(),
                                           type=type(exc).__name__, message=str(exc), cpu_only=True))
            return 1
    names = ("PLAN.md", "plan.json", "contract.py", "cli.py", "gpu_lock.py", "fixtures.py", "qualification.py", SCRIPT.name)
    result = dict(status="running", cpu_only=True, live_qualification=False, build_qualified=False,
                  operator_qualified=False, started_utc=stamp(), platform=sys.platform,
                  kernel=platform.release(), python=platform.python_version(), top_probe_pid=os.getpid(),
                  source_sha256={str((HERE / name).relative_to(ROOT)): sha((HERE / name).read_bytes()) for name in names},
                  qualification_registered=json.loads((HERE / "plan.json").read_bytes())["registered"],
                  supervisor_argv_marker=[str(CLI_MARKER), "qualify"],
                  argv_marker_is_probe_only=True, wait_timeout_seconds=WAIT_SECONDS, cases=[],
                  no_torch_or_triton_imports=no_gpu_imports(), gpu_queries=0, operator_calls=0)
    if sys.platform != "linux":
        result.update(status="refused", reason="Linux only; no process tests or prctl calls executed")
        write_result(args.output, result)
        return 2
    import contract
    import gpu_lock
    old_subreaper = None
    probes = Probes(result)
    saved = {name: os.environ.get(name) for name in ("TMPDIR", gpu_lock.INHERITED_FD, gpu_lock.SUPERVISOR_PID)}
    previous_handlers = {number: signal.getsignal(number) for number in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)}
    stopping = False

    def interrupted(signum, frame):
        nonlocal stopping
        if not stopping:
            stopping = True
            raise RuntimeError("CPU lifecycle probe interrupted by " + signal.Signals(signum).name)

    try:
        if not no_gpu_imports():
            raise RuntimeError("CPU-only probe refuses an interpreter with Torch/Triton already imported")
        if args.output is not None and args.output.exists():
            raise FileExistsError("Lifecycle output already exists")
        native = args.native_summary.read_bytes()
        contract.validate_native_closure(json.loads(native))
        result["native_summary_sha256"] = sha(native)
        old_subreaper = subreaper_state()
        prctl(36, 1)  # PR_SET_CHILD_SUBREAPER, so actual orphan wait statuses can be reaped.
        if subreaper_state() != 1:
            raise RuntimeError("Linux did not enable the top-probe child-subreaper state")
        result["child_subreaper_enabled"] = True
        for number in previous_handlers:
            signal.signal(number, interrupted)
        with tempfile.TemporaryDirectory(prefix="linux-lifecycle-CPU-private-") as private:
            os.environ["TMPDIR"] = private
            os.environ.pop(gpu_lock.INHERITED_FD, None)
            os.environ.pop(gpu_lock.SUPERVISOR_PID, None)
            try:
                probes.case("parent_death")
                if stopping:
                    raise RuntimeError("CPU lifecycle probe stopped before the second case")
                probes.case("before_arm_parent_exit")
            finally:
                stopping = True
                result["final_cleanup"] = probes.cleanup()
        result["status"] = "passed" if len(result["cases"]) == 2 and all(case["status"] == "passed" for case in result["cases"]) and result["final_cleanup"]["complete"] else "failed"
    except Exception as exc:
        result.update(status="failed", error=dict(type=type(exc).__name__, message=str(exc)))
    finally:
        stopping = True
        if probes.live:
            result["emergency_cleanup"] = probes.cleanup()
        if old_subreaper is not None:
            try:
                prctl(36, old_subreaper)
                result["previous_subreaper_state_restored"] = True
            except Exception as exc:
                result.update(status="failed", restore_error=str(exc))
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        for number, handler in previous_handlers.items():
            signal.signal(number, handler)
    result.update(finished_utc=stamp(), no_torch_or_triton_imports=no_gpu_imports(), gpu_queries=0, operator_calls=0)
    if not no_gpu_imports():
        result["status"] = "failed"
    write_result(args.output, result)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
