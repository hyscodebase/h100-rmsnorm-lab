"""Internal Linux sampler-child guard; no NVML/CUDA or public entry point.

Must run after the future child registration/source gate and before loading
NVML. CPU tests mock prctl; they do not establish native parent-death proof.
"""
import ctypes
import fcntl
import os
from pathlib import Path
import signal
import stat
import sys

ROOT=Path(__file__).resolve().parents[2]
WORKER_SCRIPT=ROOT/'experiments/process-sampler-diagnostic/cli.py'
_GUARDED=None


def lock_path():return Path(os.environ.get('TMPDIR') or '/tmp')/f'rmsnorm-vllm-{os.getuid()}.lock'


def validate_lock(fd):
    if type(fd) is not int or fd<0:raise ValueError('Explicit inherited host-lock descriptor required')
    held,named=os.fstat(fd),lock_path().stat(follow_symlinks=False)
    if (not stat.S_ISREG(held.st_mode) or not stat.S_ISREG(named.st_mode)
            or held.st_uid!=os.getuid() or named.st_uid!=os.getuid()
            or (held.st_dev,held.st_ino)!=(named.st_dev,named.st_ino)):
        raise ValueError('Sampler host-lock identity differs')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)


def parent_is_worker(pid):
    try:args=(Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\x00')
    except OSError:return False
    return str(WORKER_SCRIPT).encode() in args and b'_worker' in args


def establish(expected_parent,lock_fd,*,require_capability):
    global _GUARDED
    require_capability();_GUARDED=None
    if sys.platform!='linux':raise ValueError('Sampler requires Linux parent-death protection')
    if type(expected_parent) is not int or expected_parent<=1 or os.getppid()!=expected_parent:
        raise ValueError('Sampler parent PID differs')
    if not parent_is_worker(expected_parent):raise ValueError('Sampler parent is not the registered internal worker')
    validate_lock(lock_fd)
    libc=ctypes.CDLL(None,use_errno=True)
    libc.prctl.argtypes=[ctypes.c_int,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong,ctypes.c_ulong]
    libc.prctl.restype=ctypes.c_int
    if libc.prctl(1,signal.SIGKILL,0,0,0)!=0:
        code=ctypes.get_errno();raise OSError(code,'Cannot arm sampler parent-death protection')
    if os.getppid()!=expected_parent:raise ValueError('Sampler parent changed while arming protection')
    _GUARDED=(os.getpid(),expected_parent,lock_fd)
    return dict(pid=os.getpid(),parent_pid=expected_parent,linux_parent_death_signal=int(signal.SIGKILL),host_lock_fd=lock_fd)


def assert_live():
    if (_GUARDED is None or sys.platform!='linux' or _GUARDED[0]!=os.getpid()
            or _GUARDED[1]!=os.getppid()):raise ValueError('Sampler lacks a live armed parent guard')
    validate_lock(_GUARDED[2])
