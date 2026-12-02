"""Real CPU thread with fake reader, never an NVML/device call."""
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest import mock
import thread_adapter as t


def fake_reader(uuid,**unused):
    def read(scheduled):
        now=time.perf_counter()
        return dict(status='partial',monotonic_seconds=now,scheduled_monotonic_seconds=scheduled,
            query_end_monotonic_seconds=time.perf_counter(),errors={'CPU_ONLY':'fabricated observation'})
    return types.SimpleNamespace(initialized=True,reason=None,trace=[],read=read,close=lambda:None)


class ThreadCPU(unittest.TestCase):
    def test_guard_refusal_precedes_output_and_reader(self):
        with tempfile.TemporaryDirectory() as directory,mock.patch.object(t,'NvmlReader') as reader:
            def refuse():raise ValueError('CPU guard')
            with self.assertRaisesRegex(ValueError,'guard'):
                t.ThreadSampler('CPU-only',Path(directory)/'never',pipeline_pin_sha256='a'*64,require_capability=refuse,
                    assert_supervised_worker=lambda:None,assert_retained_lock=lambda:None)
            reader.assert_not_called();self.assertFalse((Path(directory)/'never').exists())

    def test_ready_stop_and_immutable_snapshot(self):
        with tempfile.TemporaryDirectory() as directory,mock.patch.object(t,'NvmlReader',side_effect=fake_reader):
            sampler=t.ThreadSampler('CPU-only',Path(directory)/'run',pipeline_pin_sha256='a'*64,require_capability=lambda:None,
                assert_supervised_worker=lambda:None,assert_retained_lock=lambda:None)
            self.addCleanup(sampler.close);sampler.start();sampler.wait_ready(2)
            result=sampler.finish(grace_seconds=2)
            self.assertTrue(result['stream_complete']);self.assertFalse(result['thread_alive'])
            self.assertEqual(result['stream']['closed']['reason'],'requested_stop')
            p=sampler.directory/'THREAD_RECEIPT.json';before=p.read_bytes();sampler.close();self.assertEqual(before,p.read_bytes())

    def test_failed_initialization_never_reports_readiness(self):
        with tempfile.TemporaryDirectory() as directory,mock.patch.object(t,'NvmlReader',return_value=types.SimpleNamespace(initialized=False,reason='CPU failure',trace=[],close=lambda:None)):
            sampler=t.ThreadSampler('CPU-only',Path(directory)/'run',pipeline_pin_sha256='a'*64,require_capability=lambda:None,
                assert_supervised_worker=lambda:None,assert_retained_lock=lambda:None)
            self.addCleanup(sampler.close);sampler.start()
            with self.assertRaisesRegex(RuntimeError,'not initialized'):sampler.wait_ready(2)
            result=sampler.finish(grace_seconds=2);self.assertFalse(result['stream_complete']);self.assertFalse(result['thread_alive'])


if __name__=='__main__':unittest.main()
