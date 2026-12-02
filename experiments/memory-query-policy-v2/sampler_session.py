"""One ready sampling lifecycle and its retained raw files; no CUDA imports."""
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import stat

from process_adapter import ProcessSampler
from thread_adapter import ThreadSampler
import sampler_metrics
import stream_contract as framing

MAX_FILE_BYTES = framing.MAX_BYTES
FILES = ('trace.jsonl', 'calls.jsonl', 'stderr.log', 'OWNERSHIP.json', 'CHILD_RECEIPT.json',
         'PROCESS_RECEIPT.json', 'THREAD_RECEIPT.json', 'snapshot-trace.jsonl', 'snapshot-calls.jsonl')


PRIVATE_BASE=Path('/tmp')


def private_root_path(output):
    digest=hashlib.sha256(str(Path(output).resolve()).encode()).hexdigest()
    return PRIVATE_BASE.resolve()/('h100-memory-policy-'+digest)


def checked_private_root(output):
    root=private_root_path(output);info=root.stat(follow_symlinks=False)
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o700
            or root.resolve()!=root):raise ValueError('Local private sampler root identity/mode differs')
    return root


def create_private_root(output):
    root=private_root_path(output);root.mkdir(mode=0o700,exist_ok=False)
    return checked_private_root(output)


class Session:
    def __init__(self, method, uuid, directory, label, artifacts, *, pipeline_pin, pipeline_pin_sha256,
                 expected_source_sha256, lock_fd, require_capability, assert_supervised_worker, assert_retained_lock, profile="full_scalar"):
        require_capability(); assert_supervised_worker(); assert_retained_lock()
        if threading.current_thread() is not threading.main_thread():
            raise ValueError('Sampler owners must be created by the stable worker main thread')
        if method not in ('same_process_thread', 'independent_process') or not re.fullmatch('[A-Za-z0-9-]{1,80}', label):
            raise ValueError('Registered method and safe unique sampler label required')
        if not re.fullmatch('[a-f0-9]{64}', str(expected_source_sha256)):
            raise ValueError('Pinned ready-source hash required')
        self.method, self.directory, self.label, self.artifacts = method, Path(directory), label, artifacts
        self.ready, self.result = None, None
        callbacks = dict(require_capability=require_capability, assert_supervised_worker=assert_supervised_worker,
                         assert_retained_lock=assert_retained_lock, pipeline_pin_sha256=pipeline_pin_sha256, profile=profile)
        try:
            if method == 'same_process_thread':
                self.adapter = ThreadSampler(uuid, directory, **callbacks)
                pid, parent = os.getpid(), os.getppid()
            else:
                self.adapter = ProcessSampler(uuid, directory, lock_fd, pipeline_pin=pipeline_pin, **callbacks)
                pid, parent = self.adapter.child.process.pid, os.getpid()
        except BaseException:
            self.preserve()
            raise
        self.expected = dict(method=method, sample_profile=profile, source_sha256=expected_source_sha256,
                             pipeline_pin_sha256=pipeline_pin_sha256, worker_pid=pid, parent_pid=parent)

    def preserve(self):
        inventory = {}
        for name in FILES:
            path = self.directory / name
            if not path.exists(): continue
            if path.is_symlink() or not path.is_file(): raise ValueError('Sampler evidence is not a regular owned file')
            size = path.stat().st_size
            with path.open('rb') as stream: raw = stream.read(MAX_FILE_BYTES)
            artifact = 'sampler-' + self.label + '-' + name
            self.artifacts[artifact] = raw
            inventory[name] = dict(artifact=artifact, sha256=hashlib.sha256(raw).hexdigest(),
                                   observed_file_bytes=size, retained_bytes=len(raw), truncated=size>len(raw))
        self.artifacts['sampler-' + self.label + '-FILES.json'] = (json.dumps(inventory, indent=2, sort_keys=True)+'\n').encode()
        return inventory

    def start(self):
        try:
            if self.method == 'same_process_thread': self.adapter.start()
            self.ready = self.adapter.wait_ready(15)
            if any(self.ready.get(name) != value for name, value in self.expected.items()):
                raise ValueError('Sampler readiness differs from pinned identity')
            return self.ready
        except BaseException:
            try: self.adapter.close()
            finally: self.preserve()
            raise

    def finish(self, begin, end):
        if self.result is not None: return self.result
        try:
            receipt = self.adapter.finish(dict(period_end_monotonic_seconds=end), grace_seconds=10)
        except BaseException:
            try: self.adapter.close()
            finally: self.preserve()
            raise
        inventory = self.preserve()
        trace_name='snapshot-trace.jsonl' if self.method=='same_process_thread' else 'trace.jsonl'
        raw=self.artifacts[inventory[trace_name]['artifact']]
        try:
            result = sampler_metrics.classify(raw, receipt, begin, end, self.expected)
        except (ValueError, UnicodeError, KeyError, TypeError) as exc:
            result = dict(status='unavailable', method=self.method, lifecycle_qualified=False,
                legacy_start_coverage_complete=False, coverage_complete=False, strict_operational_eligible=False,
                samples=[], sample_count=0, classification_error=type(exc).__name__+': '+str(exc)[:512])
        if any(item['truncated'] for item in inventory.values()):
            result.update(lifecycle_qualified=False, coverage_complete=False, strict_operational_eligible=False)
        result.update(raw_files=inventory, lifecycle_receipt=receipt, expected_ready_identity=self.expected,
            cpu_scope='Parent replay-loop CPU excludes the separate sampler process; no total CPU saving is inferred')
        self.result = result
        return result

    def close(self):
        if self.result is not None: return self.result
        try: return self.adapter.close()
        finally: self.preserve()
