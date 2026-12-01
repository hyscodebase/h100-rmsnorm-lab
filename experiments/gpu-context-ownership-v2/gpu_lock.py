"""Nonblocking host lock shared with every native RMSNorm GPU wrapper."""
import fcntl
import ctypes
import os
from pathlib import Path
import signal
import stat
import sys

INHERITED_FD = "CURRENT_VLLM_GPU_LOCK_FD"
SUPERVISOR_PID = "CURRENT_VLLM_SUPERVISOR_PID"
_PROCESS_LIFETIME_FDS = set()
_GUARDED_PID = None
_SUPERVISOR_PID = None


def lock_path():
    return Path(os.environ.get("TMPDIR") or "/tmp") / f"rmsnorm-vllm-{os.getuid()}.lock"


def validate_fd(fd, path):
    held, named = os.fstat(fd), path.stat(follow_symlinks=False)
    if (not stat.S_ISREG(held.st_mode) or not stat.S_ISREG(named.st_mode)
            or held.st_uid != os.getuid() or named.st_uid != os.getuid()
            or (held.st_dev, held.st_ino) != (named.st_dev, named.st_ino)):
        raise ValueError("Inherited host GPU lock descriptor does not name the same owned regular lock file")


class HostLock:
    def __init__(self, fd, path):
        self.fd, self.path = fd, path
        self.process_lifetime = False

    def retain_until_process_exit(self):
        # A bare fd is deliberately left open until OS process teardown. Python
        # atexit/file-finalization order cannot prove CUDA-context teardown ended.
        self.process_lifetime = True
        _PROCESS_LIFETIME_FDS.add(self.fd)
        return self

    def child_environment(self):
        return {**os.environ, INHERITED_FD: str(self.fd), SUPERVISOR_PID: str(os.getpid())}

    def close(self):
        if self.fd is not None and not self.process_lifetime:
            os.close(self.fd)
            self.fd = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def acquire():
    path = lock_path()
    inherited = os.environ.get(INHERITED_FD)
    fd = None
    try:
        if inherited is not None:
            if not inherited.isdecimal():
                raise ValueError("Inherited GPU lock fd must be an explicit decimal descriptor")
            original = int(inherited)
            validate_fd(original, path)
            fd = os.dup(original)
        else:
            fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
        validate_fd(fd, path)
        try:
            # Reuses an already-held inherited open-file description without
            # unlocking it. An unlocked valid descriptor is acquired here.
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Shared host GPU lock is busy; no GPU work may begin") from exc
        validate_fd(fd, path)
        return HostLock(fd, path)
    except BaseException:
        if fd is not None:
            os.close(fd)
        raise


def assert_retained_for_runtime():
    for fd in _PROCESS_LIFETIME_FDS:
        try:
            validate_fd(fd, lock_path())
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except (OSError, ValueError):
            continue
    raise ValueError("Runtime requires a validated shared host lock retained until OS process exit")


def _is_qualify_supervisor(pid):
    proc = Path("/proc") / str(pid)
    arguments = [os.fsdecode(value) for value in (proc / "cmdline").read_bytes().split(b"\0") if value]
    parent_cwd = (proc / "cwd").resolve(strict=True)
    expected = Path(__file__).with_name("cli.py").resolve()
    return any(arguments[index + 1] == "qualify"
               and (Path(argument) if Path(argument).is_absolute() else parent_cwd / argument).resolve() == expected
               for index, argument in enumerate(arguments[:-1]) if not argument.startswith("-"))


def establish_supervised_worker():
    """Linux worker-only guard, called after false-registration refusal and before imports."""
    global _GUARDED_PID, _SUPERVISOR_PID
    _GUARDED_PID = _SUPERVISOR_PID = None
    raw_parent, raw_fd = os.environ.get(SUPERVISOR_PID), os.environ.get(INHERITED_FD)
    if (raw_parent is None or not raw_parent.isdecimal() or int(raw_parent) <= 1
            or raw_fd is None or not raw_fd.isdecimal()):
        raise ValueError("INTERNAL worker requires an explicit supervisor PID and inherited host-lock descriptor")
    expected = int(raw_parent)
    if os.getppid() != expected:
        raise ValueError("Worker parent differs from its declared live supervisor")
    validate_fd(int(raw_fd), lock_path())
    if sys.platform != "linux":
        raise ValueError("The GPU worker requires Linux parent-death protection")
    if not _is_qualify_supervisor(expected):
        raise ValueError("INTERNAL worker parent must be the public cli.py qualify supervisor")
    # The supervisor temporarily blocks startup signals across Popen+assignment.
    # Restore worker delivery before any source/build/runtime work.
    signal.pthread_sigmask(signal.SIG_UNBLOCK, (signal.SIGTERM, signal.SIGHUP, signal.SIGINT))
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:  # Linux PR_SET_PDEATHSIG
        error = ctypes.get_errno()
        raise OSError(error, "Cannot arm Linux parent-death protection: " + os.strerror(error))
    # Cover a supervisor death between the first PPID read and prctl registration.
    if os.getppid() != expected:
        raise ValueError("Supervisor exited while the worker armed parent-death protection")
    _GUARDED_PID, _SUPERVISOR_PID = os.getpid(), expected


def assert_supervised_worker():
    if (sys.platform != "linux" or _GUARDED_PID != os.getpid() or _SUPERVISOR_PID is None
            or os.getppid() != _SUPERVISOR_PID):
        raise ValueError("Runtime requires this Linux worker's armed live-supervisor guard")
