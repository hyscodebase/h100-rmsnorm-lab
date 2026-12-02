"""Mocked Linux guard/ctypes tests; never arm prctl in this test process."""
import ctypes
import os
import signal
import tempfile
import types
import unittest
from unittest import mock
import sampler_guard as g


class Function:
    def __init__(self,status=0):self.status=status;self.calls=[]
    def __call__(self,*args):self.calls.append(args);return self.status


class GuardCPU(unittest.TestCase):
    def setUp(self):
        g._GUARDED=None
        self.addCleanup(lambda:setattr(g,'_GUARDED',None))

    def test_capability_refusal_precedes_os_and_library_work(self):
        def refuse():raise ValueError('CPU-only refusal')
        with mock.patch.object(g,'validate_lock') as lock,mock.patch.object(g.ctypes,'CDLL') as loader:
            with self.assertRaisesRegex(ValueError,'refusal'):g.establish(123,4,require_capability=refuse)
            lock.assert_not_called();loader.assert_not_called()

    def test_parent_identity_refusal_precedes_prctl(self):
        with mock.patch.object(g.sys,'platform','linux'),mock.patch.object(g.os,'getppid',return_value=123),mock.patch.object(g,'parent_is_worker',return_value=False),mock.patch.object(g.ctypes,'CDLL') as loader:
            with self.assertRaisesRegex(ValueError,'registered internal worker'):g.establish(123,4,require_capability=lambda:None)
            loader.assert_not_called()

    def test_mock_prctl_uses_expected_abi_and_parent_is_rechecked(self):
        function=Function();lib=types.SimpleNamespace(prctl=function)
        with mock.patch.object(g.sys,'platform','linux'),mock.patch.object(g.os,'getppid',return_value=123),mock.patch.object(g,'parent_is_worker',return_value=True),mock.patch.object(g,'validate_lock') as lock,mock.patch.object(g.ctypes,'CDLL',return_value=lib):
            proof=g.establish(123,4,require_capability=lambda:None);g.assert_live()
            self.assertEqual(function.calls,[(1,signal.SIGKILL,0,0,0)])
            self.assertEqual(function.restype,ctypes.c_int);self.assertEqual(function.argtypes[1:], [ctypes.c_ulong]*4)
            self.assertEqual(proof['parent_pid'],123);self.assertEqual(lock.call_count,2)
        with mock.patch.object(g.sys,'platform','linux'),mock.patch.object(g.os,'getppid',side_effect=[123,124]),mock.patch.object(g,'parent_is_worker',return_value=True),mock.patch.object(g,'validate_lock'),mock.patch.object(g.ctypes,'CDLL',return_value=lib):
            with self.assertRaisesRegex(ValueError,'parent changed'):g.establish(123,4,require_capability=lambda:None)
        self.assertIsNone(g._GUARDED)

    def test_wrong_inode_is_refused_on_a_private_cpu_lock_file(self):
        with tempfile.TemporaryDirectory(prefix='sampler-guard-CPU-') as directory,mock.patch.dict(os.environ,{'TMPDIR':directory}):
            g.lock_path().touch();other=g.lock_path().with_name('other');other.touch()
            fd=os.open(other,os.O_RDWR)
            try:
                with self.assertRaisesRegex(ValueError,'identity differs'):g.validate_lock(fd)
            finally:os.close(fd)


if __name__=='__main__':unittest.main()
