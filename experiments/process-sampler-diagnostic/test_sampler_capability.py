"""CPU source-pin fixtures; mocks never authorize an actual native reader."""
import copy
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import sampler_capability as cap


class ChildSourceCPU(unittest.TestCase):
    def test_actual_false_registration_precedes_pin_and_git_reads(self):
        with mock.patch.object(cap.protocol, 'pipeline_pin_identity') as literal:
            with self.assertRaisesRegex(ValueError, 'registered=false'):
                plan=cap.protocol.load_plan();plan['registered']=False
                cap.verify(plan, '/DOES_NOT_EXIST', '0'*64)
            literal.assert_not_called()

    def fixture(self, root):
        path = root / 'CPU_ONLY_pin.json'; path.write_bytes(b'{"CPU_ONLY_SYNTHETIC":true}\n')
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        return path, digest, dict(pipeline_pin_sha256=digest, qualification_revision='a'*40)

    def test_source_token_is_pid_and_plan_bound_and_is_not_gpu_prepared(self):
        with tempfile.TemporaryDirectory() as directory:
            path, digest, identity = self.fixture(Path(directory))
            plan = dict(registered=True, CPU_ONLY_SYNTHETIC=True)
            with mock.patch.object(cap.protocol, 'require_registered'), mock.patch.object(cap.protocol, 'pipeline_pin_identity', return_value=identity):
                token = cap.verify(plan, path, digest)
            self.assertIn('no CUDA', cap.require(token, plan)['scope'])
            with self.assertRaisesRegex(ValueError, 'immutable source'):
                cap.require(token, dict(plan, changed=True))
            forged = cap.ChildSource(token.pid, token.plan_sha256, token.pipeline_pin_sha256, token.qualification_revision, object())
            with self.assertRaises(ValueError): cap.require(forged, plan)
            with mock.patch.object(cap.os, 'getpid', return_value=token.pid+1):
                with self.assertRaises(ValueError): cap.require(token, plan)
            with self.assertRaisesRegex(ValueError, 'verified protocol capability'):
                cap.protocol.require_prepared(token, plan)

    def test_source_scoped_native_token_is_refused_by_gpu_entry(self):
        with mock.patch.object(cap.protocol,'require_prepared',return_value={'capability_scope':'sampler_native'}):
            with self.assertRaisesRegex(ValueError,'cannot enter CUDA runtime'):
                cap.protocol.require_gpu_prepared(object(),{'CPU_ONLY_SYNTHETIC':True})

    def test_changed_or_symlink_pin_never_reaches_literal_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            path, digest, identity = self.fixture(Path(directory)); plan = dict(registered=True)
            with mock.patch.object(cap.protocol, 'require_registered'), mock.patch.object(cap.protocol, 'pipeline_pin_identity') as literal:
                with self.assertRaisesRegex(ValueError, 'differs from parent'):
                    cap.verify(plan, path, '0'*64)
                link = path.with_name('link'); link.symlink_to(path)
                with self.assertRaisesRegex(ValueError, 'regular external'):
                    cap.verify(plan, link, digest)
                literal.assert_not_called()


if __name__ == '__main__':
    unittest.main()
