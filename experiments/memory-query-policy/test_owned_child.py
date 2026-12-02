"""Real temporary CPU child fixtures; never NVML/GPU/native qualification."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from owned_child import OwnedChild

READY='''import os,sys,json,hashlib,time
from pathlib import Path
print(json.dumps(dict(kind='ready',schema_version=1,worker_pid=os.getpid(),parent_pid=os.getppid(),status='initialized',source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),flush=True)
'''


class ChildCPU(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='sampler-child-CPU-')
        self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def spawn(self,body):
        source=self.root/'CPU_ONLY_fake_child.py';source.write_text(body)
        child=OwnedChild(source,self.root/'run',hashlib.sha256(source.read_bytes()).hexdigest(),
            require_capability=lambda:None,assert_supervised_worker=lambda:None,assert_retained_lock=lambda:None)
        self.addCleanup(child.close);return child

    def test_capability_or_lock_refusal_creates_no_child_or_output(self):
        script=self.root/'fake.py';script.write_text('pass')
        for target in ('require_capability','assert_supervised_worker','assert_retained_lock'):
            callbacks={n:lambda:None for n in ('require_capability','assert_supervised_worker','assert_retained_lock')}
            def refuse():raise ValueError('CPU fixture refused')
            callbacks[target]=refuse
            with mock.patch('subprocess.Popen') as popen:
                with self.assertRaisesRegex(ValueError,'refused'):OwnedChild(script,self.root/'never','0'*64,**callbacks)
                popen.assert_not_called()
            self.assertFalse((self.root/'never').exists())

    def test_source_pin_refusal_precedes_spawn(self):
        script=self.root/'fake.py';script.write_text('pass')
        with mock.patch('subprocess.Popen') as popen:
            with self.assertRaisesRegex(ValueError,'source differs'):
                OwnedChild(script,self.root/'never','0'*64,require_capability=lambda:None,
                    assert_supervised_worker=lambda:None,assert_retained_lock=lambda:None)
            popen.assert_not_called()

    def test_ready_stop_and_closed_frame_are_waited_and_preserved(self):
        child=self.spawn(READY+"sys.stdin.readline()\nprint(json.dumps(dict(kind='closed',sample_count=0)),flush=True)\n")
        ready=child.wait_ready(2);self.assertEqual(ready['worker_pid'],child.process.pid)
        result=child.finish(dict(CPU_FIXTURE_ONLY=True),grace_seconds=2)
        self.assertEqual(result['returncode'],0);self.assertFalse(result['forced_kill'])
        self.assertTrue(result['child_waited']);self.assertTrue(result['stream_complete'])
        self.assertTrue((child.directory/'OWNERSHIP.json').exists())
        self.assertEqual(json.loads((child.directory/'CHILD_RECEIPT.json').read_bytes())['pid'],child.process.pid)
        before=(child.directory/'CHILD_RECEIPT.json').read_bytes();child.close()
        self.assertEqual(before,(child.directory/'CHILD_RECEIPT.json').read_bytes())

    def test_zero_exit_without_close_frame_remains_incomplete(self):
        child=self.spawn(READY+'sys.stdin.readline()\n')
        child.wait_ready(2);result=child.finish(grace_seconds=2)
        self.assertEqual(result['returncode'],0);self.assertFalse(result['stream_complete'])

    def test_startup_timeout_kills_only_the_owned_child_and_waits(self):
        child=self.spawn('import time\ntime.sleep(60)\n')
        with self.assertRaisesRegex(TimeoutError,'startup'):child.wait_ready(.1)
        self.assertIsNotNone(child.process.poll());self.assertTrue(child.result['forced_kill'])
        self.assertFalse(child.result['stream_complete']);self.assertTrue(child.result['child_waited'])

    def test_stop_timeout_does_not_turn_partial_stream_into_success(self):
        child=self.spawn(READY+'sys.stdin.readline()\ntime.sleep(60)\n')
        child.wait_ready(2);result=child.finish(grace_seconds=.1)
        self.assertTrue(result['forced_kill']);self.assertFalse(result['stream_complete'])
        self.assertEqual(result['reason'],'forced_after_stop_deadline');self.assertIsNotNone(child.process.poll())

    def test_wrong_ready_identity_is_rejected_and_raw_bytes_survive(self):
        child=self.spawn(READY.replace('parent_pid=os.getppid()','parent_pid=1')+'time.sleep(60)\n')
        with self.assertRaisesRegex(ValueError,'identity'):child.wait_ready(2)
        self.assertTrue(child.result['forced_kill']);self.assertGreater(child.result['trace_bytes'],0)
        self.assertIn('"parent_pid": 1',child.trace_path.read_text())


if __name__=='__main__':unittest.main()
