"""Prospective owned-process adapter; no sealed capability or GPU admission."""
import hashlib
import json
import os
from pathlib import Path
import re

from owned_child import OwnedChild

ENTRY = Path(__file__).with_name('sampler_entry.py')


class ProcessSampler:
    def __init__(self, uuid, directory, lock_fd, *, pipeline_pin, pipeline_pin_sha256, require_capability,
                 assert_supervised_worker, assert_retained_lock, profile="full_scalar"):
        require_capability(); assert_supervised_worker(); assert_retained_lock()
        if not re.fullmatch('[a-f0-9]{64}',str(pipeline_pin_sha256)):
            raise ValueError('Explicit sampler source pin hash required')
        self.pipeline_pin_sha256=pipeline_pin_sha256
        if profile not in ("full_scalar","omit_memory_info"):raise ValueError("Unsupported query profile")
        self.profile=profile
        if type(lock_fd) is not int or lock_fd < 0:
            raise ValueError('Explicit shared-lock descriptor required')
        self.directory, self.result = Path(directory), None
        # The future registered entry will decode this bounded, non-secret request
        # only after its immutable source gate. Current entry always refuses.
        request = dict(uuid=uuid, directory=str(self.directory.resolve()), parent_pid=os.getpid(), lock_fd=lock_fd,
            pipeline_pin=str(Path(pipeline_pin).resolve()),pipeline_pin_sha256=pipeline_pin_sha256,profile=profile)
        encoded = json.dumps(request, separators=(',', ':'), allow_nan=False)
        if len(encoded.encode()) > 4096:
            raise ValueError('Sampler request exceeds bound')
        self.child = OwnedChild(ENTRY, self.directory, hashlib.sha256(ENTRY.read_bytes()).hexdigest(),
            require_capability=require_capability, assert_supervised_worker=assert_supervised_worker,
            assert_retained_lock=assert_retained_lock, arguments=('--request', encoded), pass_fds=(lock_fd,))

    def wait_ready(self, timeout_seconds=15):
        ready=self.child.wait_ready(timeout_seconds)
        if ready.get('method')!='independent_process' or ready.get('pipeline_pin_sha256')!=self.pipeline_pin_sha256 or ready.get('sample_profile')!=self.profile:
            self.child.close()
            raise ValueError('Sampler ready method/source pin differs')
        return ready

    def finish(self, payload=None, grace_seconds=3):
        if self.result is not None:
            return self.result
        self.result = self.child.finish(payload, grace_seconds)
        self.result['method'] = 'independent_process'
        (self.directory / 'PROCESS_RECEIPT.json').write_text(json.dumps(self.result, indent=2, sort_keys=True) + '\n')
        return self.result

    def close(self):
        if self.result is not None:
            return self.result
        self.result = self.child.close()
        return self.result
