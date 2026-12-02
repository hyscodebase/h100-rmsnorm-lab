"""Prospective child integration; the public entry refuses the unregistered draft.

Internal functions are exercised with CPU mocks only. This is not a sealed
registered runtime or native parent-death/NVML qualification.
"""
import hashlib
import os
from pathlib import Path
import resource
import select
import stat
import sys

import stream_contract as framing

HERE = Path(__file__).resolve().parent


def bind_output(directory):
    directory = Path(directory)
    info = directory.stat(follow_symlinks=False)
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) != 0o700:
        raise ValueError('Private owned sampler directory required')
    for fd, name in ((1, 'trace.jsonl'), (2, 'stderr.log')):
        held, named = os.fstat(fd), (directory / name).stat(follow_symlinks=False)
        if (not stat.S_ISREG(held.st_mode) or not stat.S_ISREG(named.st_mode)
                or held.st_uid != os.getuid() or held.st_nlink != 1
                or stat.S_IMODE(held.st_mode) != 0o600
                or (held.st_dev, held.st_ino) != (named.st_dev, named.st_ino)):
            raise ValueError('Sampler output descriptor is not the private owned file')
    # Applies to each regular output file, including stderr, before native work.
    resource.setrlimit(resource.RLIMIT_FSIZE, (framing.MAX_BYTES, framing.MAX_BYTES))


class StopInput:
    def __init__(self, descriptor=0):
        self.descriptor, self.pending, self.done = descriptor, b'', False

    def poll(self, timeout):
        if self.done:
            return dict(input_closed=True)
        ready, _, _ = select.select([self.descriptor], [], [], timeout)
        if not ready:
            return None
        data = os.read(self.descriptor, framing.MAX_LINE + 1)
        if not data:
            self.done = True
            return dict(input_closed=True, incomplete_command_hex=self.pending.hex())
        self.pending += data
        if len(self.pending) > framing.MAX_LINE:
            raise ValueError('Oversized sampler stop command')
        if b'\n' not in self.pending:
            return None
        if not self.pending.endswith(b'\n') or self.pending.count(b'\n') != 1:
            raise ValueError('Exactly one stop command required')
        command = framing.strict_json(self.pending)
        if set(command) != {'kind', 'payload'} or command['kind'] != 'stop':
            raise ValueError('Invalid sampler stop command')
        self.done = True
        # A non-None payload is the shared core's explicit stop acknowledgement.
        return dict(requested=True, payload=command['payload'])


def run_child(request, *, require_capability):
    require_capability()  # Must authenticate complete published source first.
    if set(request) != {'uuid', 'parent_pid', 'lock_fd', 'directory','pipeline_pin','pipeline_pin_sha256','profile'}:
        raise ValueError('Sampler child request fields differ')
    import sampler_guard
    proof = sampler_guard.establish(request['parent_pid'], request['lock_fd'], require_capability=require_capability)
    bind_output(request['directory'])
    from event_log import EventLog
    from nvml_reader import NvmlReader
    from sampler_core import run_loop
    # OwnedChild opens the bounded stdout file; this writer owns only a duplicate.
    stdout = os.fdopen(os.dup(1), 'wb', buffering=0)
    def append(frame):
        raw = framing.encode(frame)
        view = memoryview(raw)
        while view:
            count = stdout.write(view)
            if count is None or count <= 0:
                raise OSError('Sampler stdout made no write progress')
            view = view[count:]
    try:
        with EventLog(Path(request['directory']) / 'calls.jsonl') as calls:
            reader = NvmlReader(request['uuid'], require_capability=require_capability, event_sink=calls.append,profile=request['profile'])
            return run_loop(reader, append, StopInput().poll, dict(
                worker_pid=os.getpid(), parent_pid=os.getppid(), method='independent_process',sample_profile=request['profile'],
                pipeline_pin_sha256=request['pipeline_pin_sha256'],
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), parent_guard=proof))
    finally:
        stdout.close()


def main():
    import protocol
    plan=protocol.load_plan();protocol.require_registered(plan)
    import argparse
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--request',required=True)
    args=parser.parse_args()
    if len(args.request.encode())>4096:raise ValueError('Sampler request exceeds bound')
    request=framing.strict_json(args.request)
    if set(request)!={'uuid','parent_pid','lock_fd','directory','pipeline_pin','pipeline_pin_sha256','profile'}:
        raise ValueError('Sampler child request fields differ')
    # Registration is checked first. Bound private files before potentially slow
    # literal Git checks; neither operation authorizes a native reader yet.
    bind_output(request['directory'])
    import sampler_capability
    source=sampler_capability.verify(plan,request['pipeline_pin'],request['pipeline_pin_sha256'])
    run_child(request,require_capability=lambda:sampler_capability.require(source,plan))


if __name__ == '__main__':
    try:
        main()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(2)
