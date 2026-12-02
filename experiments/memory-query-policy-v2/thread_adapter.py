"""Internal prospective thread adapter. No CUDA imports or public entry point."""
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import threading

from event_log import EventLog
from nvml_reader import NvmlReader
from sampler_core import run_loop
import stream_contract as framing


class ThreadSampler:
    def __init__(self,uuid,directory,*,pipeline_pin_sha256,require_capability,assert_supervised_worker,assert_retained_lock,profile="full_scalar"):
        require_capability();assert_supervised_worker();assert_retained_lock()
        if not re.fullmatch('[a-f0-9]{64}',str(pipeline_pin_sha256)):raise ValueError('Explicit sampler source pin hash required')
        self.pipeline_pin_sha256=pipeline_pin_sha256
        if profile not in ("full_scalar","omit_memory_info"):raise ValueError("Unsupported query profile")
        self.profile=profile
        self.uuid,self.require_capability=uuid,require_capability
        self.directory=Path(directory);self.directory.mkdir(mode=0o700,exist_ok=False)
        self.trace_path,self.calls_path=self.directory/'trace.jsonl',self.directory/'calls.jsonl'
        self.trace,self.calls=EventLog(self.trace_path),EventLog(self.calls_path)
        self.queue=queue.Queue(maxsize=1);self.ready_event=threading.Event()
        self.reader,self.ready,self.error,self.result=None,None,None,None
        self.thread=None

    def _poll_stop(self,timeout):
        try:return self.queue.get(timeout=timeout)
        except queue.Empty:return None

    def _append(self,frame):
        self.trace.append(frame)
        if frame['kind']=='ready':self.ready=frame;self.ready_event.set()

    def _run(self):
        try:
            self.reader=NvmlReader(self.uuid,require_capability=self.require_capability,event_sink=self.calls.append,profile=self.profile)
            run_loop(self.reader,self._append,self._poll_stop,dict(worker_pid=os.getpid(),parent_pid=os.getppid(),
                method='same_process_thread',sample_profile=self.profile,pipeline_pin_sha256=self.pipeline_pin_sha256,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
        except BaseException as exc:self.error=type(exc).__name__+': '+str(exc)
        finally:self.trace.close();self.calls.close();self.ready_event.set()

    def start(self):
        if self.thread is not None:raise ValueError('Sampler thread already started')
        self.thread=threading.Thread(target=self._run,name='diagnostic-nvml-reader',daemon=True);self.thread.start()

    def wait_ready(self,timeout_seconds=15):
        if self.thread is None:raise ValueError('Sampler was not started')
        if not 0<timeout_seconds<=30:raise ValueError('Bounded ready timeout required')
        if not self.ready_event.wait(timeout_seconds):raise TimeoutError('Thread sampler startup deadline')
        if self.ready is None or self.error:raise RuntimeError(self.error or 'Thread exited without readiness')
        return self.ready

    def finish(self,payload=None,grace_seconds=10):
        if self.result is not None:return self.result
        if self.thread is None:raise ValueError('Sampler was not started')
        if not 0<grace_seconds<=10:raise ValueError('Bounded thread-stop grace required')
        try:self.queue.put_nowait(dict(requested=True,payload=payload))
        except queue.Full:pass
        self.thread.join(grace_seconds)
        raw=self.trace_path.read_bytes();calls=self.calls_path.read_bytes();parsed=None;parse_error=None
        try:parsed=framing.parse(raw,require_closed=False)
        except (ValueError,UnicodeError) as exc:parse_error=type(exc).__name__+': '+str(exc)
        # Freeze immutable snapshots even if an unqualified timed-out daemon
        # still owns the live file. Neither snapshot claims a closed reader.
        for name,data in (('snapshot-trace.jsonl',raw),('snapshot-calls.jsonl',calls)):
            with (self.directory/name).open('xb') as stream:stream.write(data)
        self.result=dict(method='same_process_thread',thread_alive=self.thread.is_alive(),error=self.error,
            stream_complete=bool(not self.thread.is_alive() and parsed and parsed['stream_complete'] and not self.error),
            stream=parsed,parse_error=parse_error,trace_sha256=hashlib.sha256(raw).hexdigest(),
            calls_sha256=hashlib.sha256(calls).hexdigest(),scope='Lifecycle/framing only; no coverage/GPU eligibility')
        (self.directory/'THREAD_RECEIPT.json').write_text(json.dumps(self.result,indent=2,sort_keys=True)+'\n')
        return self.result

    def close(self):
        if self.result is not None:return self.result
        if self.thread is not None:return self.finish()
        self.trace.close();self.calls.close()
