"""Internal bounded child lifecycle. No NVML/CUDA imports or public entry point.

The future sealed controller must authenticate the complete child/reader source
and establish Linux parent-death protection in the actual child before native
qualification. This generic owner alone does not implement sampling/admission.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import stream_contract as framing


class OwnedChild:
    def __init__(self,script,directory,source_sha256,*,require_capability,
                 assert_supervised_worker,assert_retained_lock,arguments=(),environment=None,pass_fds=()):
        require_capability();assert_supervised_worker();assert_retained_lock()
        script=Path(script)
        if script.is_symlink() or not script.is_file() or hashlib.sha256(script.read_bytes()).hexdigest()!=source_sha256:
            raise ValueError('Pinned child source differs')
        if any(type(fd) is not int or fd<0 for fd in pass_fds) or len(set(pass_fds))!=len(pass_fds):
            raise ValueError('Explicit unique inherited descriptors required')
        self.directory=Path(directory);self.directory.mkdir(mode=0o700,exist_ok=False)
        self.trace_path=self.directory/'trace.jsonl';self.stderr_path=self.directory/'stderr.log'
        self.source_sha256=source_sha256;self.parent_pid=os.getpid();self.forced_kill=False
        self.events=[];self.ready=None;self.result=None
        argv=[sys.executable,'-B','-u',str(script.resolve()),*arguments]
        if any(not isinstance(v,str) or '\x00' in v for v in argv):raise ValueError('Invalid child argument')
        flags=os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW
        out=os.open(self.trace_path,flags,0o600)
        try:
            err=os.open(self.stderr_path,flags,0o600)
            try:
                self.process=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=out,stderr=err,
                    close_fds=True,start_new_session=False,env=environment,pass_fds=tuple(pass_fds))
            finally:os.close(err)
        finally:os.close(out)
        self.events.append(dict(event='spawned',pid=self.process.pid,monotonic_seconds=time.perf_counter()))
        try:
            (self.directory/'OWNERSHIP.json').write_text(json.dumps(dict(argv=argv,pid=self.process.pid,
                parent_pid=self.parent_pid,source_sha256=source_sha256,pass_fds=list(pass_fds),
                scope='This Popen child only; no process-group or arbitrary-PID signal API'),indent=2)+'\n')
        except BaseException:
            self._kill_wait('ownership_record_failure');raise

    def _raw(self):
        if self.trace_path.stat().st_size>framing.MAX_BYTES:raise ValueError('Child trace byte cap exceeded')
        return self.trace_path.read_bytes()

    def _kill_wait(self,reason):
        if self.process.poll() is None:
            self.process.kill();self.forced_kill=True
            self.events.append(dict(event='killed_owned_child',reason=reason,pid=self.process.pid,monotonic_seconds=time.perf_counter()))
        self.process.wait(timeout=5)
        self._close_input()

    def _close_input(self):
        if self.process.stdin and not self.process.stdin.closed:
            try:self.process.stdin.close()
            except BrokenPipeError:pass

    def _receipt(self,reason):
        raw=self._raw();parsed=None;error=None
        try:parsed=framing.parse(raw,require_closed=False)
        except (ValueError,UnicodeError) as exc:error=type(exc).__name__+': '+str(exc)
        self.result=dict(reason=reason,pid=self.process.pid,parent_pid=self.parent_pid,
            returncode=self.process.returncode,forced_kill=self.forced_kill,child_waited=self.process.poll() is not None,
            stream_complete=bool(parsed and parsed['stream_complete']),stream=parsed,parse_error=error,
            trace_sha256=hashlib.sha256(raw).hexdigest(),trace_bytes=len(raw),events=self.events,
            scope='Lifecycle/framing only; no GPU or observation-coverage eligibility follows')
        (self.directory/'CHILD_RECEIPT.json').write_text(json.dumps(self.result,indent=2,sort_keys=True)+'\n')
        return self.result

    def wait_ready(self,timeout_seconds=15):
        if not 0<timeout_seconds<=30:raise ValueError('Bounded startup timeout required')
        deadline=time.perf_counter()+timeout_seconds
        try:
            while time.perf_counter()<deadline:
                raw=self._raw()
                if b'\n' in raw:
                    parsed=framing.parse(raw,require_closed=False);ready=parsed['ready']
                    if (ready.get('worker_pid')!=self.process.pid or ready.get('parent_pid')!=self.parent_pid
                            or ready.get('status')!='initialized' or ready.get('source_sha256')!=self.source_sha256):
                        raise ValueError('Child ready identity/initialization differs')
                    if self.process.poll() is not None:raise ValueError('Child exited before live readiness')
                    self.ready=ready;self.events.append(dict(event='ready',monotonic_seconds=time.perf_counter()));return ready
                if self.process.poll() is not None:raise ValueError('Child exited without readiness')
                time.sleep(.01)
            raise TimeoutError('Child startup deadline exceeded')
        except BaseException:
            self._kill_wait('startup_failure');self._receipt('startup_failure');raise

    def finish(self,stop_payload=None,grace_seconds=3):
        if not 0<grace_seconds<=10:raise ValueError('Bounded stop grace required')
        if self.ready is None:raise ValueError('Stop protocol requires verified readiness')
        if self.process.poll() is None:
            try:
                self.process.stdin.write(framing.encode(dict(kind='stop',payload=stop_payload)))
                self.process.stdin.flush()
            except BrokenPipeError:self.events.append(dict(event='stop_pipe_already_closed'))
        try:self.process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:self._kill_wait('stop_deadline')
        finally:
            self._close_input()
        return self._receipt('requested_stop' if not self.forced_kill else 'forced_after_stop_deadline')

    def close(self):
        if self.result is not None and self.process.poll() is not None:return self.result
        self._kill_wait('caller_cleanup')
        return self._receipt('caller_cleanup')

    def __enter__(self):return self
    def __exit__(self,*unused):self.close()
