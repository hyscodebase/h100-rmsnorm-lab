"""Real CPU-only fake children and refusal checks; no NVML/Linux qualification."""
import os
import json
import shutil
import protocol
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import process_adapter as adapter
import sampler_entry as entry
import stream_contract as framing


FIXTURE = '''import os,sys,json,hashlib
from pathlib import Path
request=json.loads(sys.argv[2]);os.fstat(request['lock_fd'])
print(json.dumps(dict(kind='ready',schema_version=1,status='initialized',method='independent_process',sample_profile=request['profile'],pipeline_pin_sha256=request['pipeline_pin_sha256'],worker_pid=os.getpid(),parent_pid=os.getppid(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())),flush=True)
sys.stdin.readline()
print(json.dumps(dict(kind='closed',sample_count=0,reason='requested_stop')),flush=True)
'''


class ProcessCPU(unittest.TestCase):
    def test_false_registration_refuses_before_os_guard_or_output(self):
        plan=protocol.load_plan();plan['registered']=False
        with mock.patch.object(protocol,'load_plan',return_value=plan),mock.patch.object(entry, 'bind_output') as bind:
            with self.assertRaisesRegex(ValueError, 'registered=false'):
                entry.main()
            bind.assert_not_called()

    def test_internal_capability_refusal_precedes_request_and_reader(self):
        def refuse():
            raise ValueError('CPU capability refusal')
        with mock.patch.object(entry, 'bind_output') as bind:
            with self.assertRaisesRegex(ValueError, 'CPU capability'):
                entry.run_child({}, require_capability=refuse)
            bind.assert_not_called()

    def test_adapter_guard_refusal_creates_no_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / 'never'
            def refuse():
                raise ValueError('CPU fixture refusal')
            with mock.patch.object(adapter, 'OwnedChild') as child:
                with self.assertRaisesRegex(ValueError, 'CPU fixture'):
                    adapter.ProcessSampler('CPU-only', target, 0, pipeline_pin='CPU_ONLY_NOT_EXECUTED',pipeline_pin_sha256='a'*64,require_capability=refuse,
                        assert_supervised_worker=lambda: None, assert_retained_lock=lambda: None)
                child.assert_not_called()
            self.assertFalse(target.exists())

    def test_cpu_fixture_inherited_descriptor_ready_stop_and_idempotence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            script = root / 'CPU_ONLY_fixture.py'
            script.write_text(FIXTURE)
            with (root / 'CPU_ONLY_lock').open('w') as lock, mock.patch.object(adapter, 'ENTRY', script):
                sampler = adapter.ProcessSampler('CPU-only', root / 'run', lock.fileno(),
                    pipeline_pin='CPU_ONLY_NOT_EXECUTED',pipeline_pin_sha256='a'*64,require_capability=lambda: None, assert_supervised_worker=lambda: None, assert_retained_lock=lambda: None)
                self.addCleanup(sampler.close)
                sampler.wait_ready(2)
                result = sampler.finish(dict(CPU_FIXTURE_ONLY=True), grace_seconds=2)
                self.assertTrue(result['stream_complete'])
                self.assertTrue(result['child_waited'])
                self.assertFalse(result['forced_kill'])
                self.assertEqual(result['method'], 'independent_process')
                receipt = (root / 'run/PROCESS_RECEIPT.json').read_bytes()
                self.assertIs(sampler.finish(), result)
                sampler.close()
                self.assertEqual(receipt, (root / 'run/PROCESS_RECEIPT.json').read_bytes())

    def test_wrong_ready_pin_kills_and_waits_only_the_owned_cpu_fixture(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);script=root/'CPU_ONLY_wrong_pin.py'
            script.write_text(FIXTURE.replace("pipeline_pin_sha256=request['pipeline_pin_sha256']", "pipeline_pin_sha256='b'*64"))
            with (root/'CPU_ONLY_lock').open('w') as lock,mock.patch.object(adapter,'ENTRY',script):
                sampler=adapter.ProcessSampler('CPU-only',root/'run',lock.fileno(),
                    pipeline_pin='CPU_ONLY_NOT_EXECUTED',pipeline_pin_sha256='a'*64,
                    require_capability=lambda:None,assert_supervised_worker=lambda:None,assert_retained_lock=lambda:None)
                self.addCleanup(sampler.close)
                with self.assertRaisesRegex(ValueError,'method/source pin differs'):sampler.wait_ready(2)
                self.assertIsNotNone(sampler.child.process.poll())
                self.assertTrue(sampler.child.result['child_waited'])
                self.assertGreater(sampler.child.result['trace_bytes'],0)

    def test_wrong_ready_profile_kills_and_waits_owned_cpu_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);script=root/'CPU_ONLY_wrong_profile.py'
            script.write_text(FIXTURE.replace("sample_profile=request['profile']","sample_profile='full_scalar'"))
            with (root/'CPU_ONLY_lock').open('w') as lock,mock.patch.object(adapter,'ENTRY',script):
                sampler=adapter.ProcessSampler('CPU-only',root/'run',lock.fileno(),profile='omit_memory_info',
                    pipeline_pin='CPU_ONLY_NOT_EXECUTED',pipeline_pin_sha256='a'*64,
                    require_capability=lambda:None,assert_supervised_worker=lambda:None,assert_retained_lock=lambda:None)
                self.addCleanup(sampler.close)
                with self.assertRaisesRegex(ValueError,'method/source pin differs'):sampler.wait_ready(2)
                self.assertIsNotNone(sampler.child.process.poll());self.assertTrue(sampler.child.result['child_waited'])

    def test_copied_false_draft_child_exits_before_native_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot=root/'snapshot/experiments/memory-query-policy-v2';snapshot.mkdir(parents=True)
            for source in Path(__file__).parent.iterdir():
                if source.is_file() and source.suffix in ('.py','.json','.md'):shutil.copyfile(source,snapshot/source.name)
            plan=json.loads((snapshot/'plan.json').read_bytes());plan['registered']=False;(snapshot/'plan.json').write_text(json.dumps(plan))
            with (root / 'CPU_ONLY_lock').open('w') as lock,mock.patch.object(adapter,'ENTRY',snapshot/'sampler_entry.py'):
                sampler = adapter.ProcessSampler('CPU-only', root / 'run', lock.fileno(),
                    pipeline_pin='CPU_ONLY_NOT_EXECUTED',pipeline_pin_sha256='a'*64,require_capability=lambda: None, assert_supervised_worker=lambda: None, assert_retained_lock=lambda: None)
                self.addCleanup(sampler.close)
                with self.assertRaisesRegex(ValueError, 'without readiness'):
                    sampler.wait_ready(2)
                result = sampler.close()
                self.assertEqual(result['returncode'], 2)
                self.assertFalse(result['stream_complete'])
                self.assertEqual((root / 'run/trace.jsonl').read_bytes(), b'')
                self.assertFalse((root / 'run/calls.jsonl').exists())
                self.assertIn(b'registered=false', (root / 'run/stderr.log').read_bytes())

    def test_stop_input_retains_partial_eof_and_rejects_extra_commands(self):
        left, right = os.pipe()
        try:
            poll = entry.StopInput(left)
            os.write(right, b'{"kind":')
            self.assertIsNone(poll.poll(0))
            os.close(right); right = None
            self.assertEqual(bytes.fromhex(poll.poll(0)['incomplete_command_hex']), b'{"kind":')
        finally:
            os.close(left)
            if right is not None:
                os.close(right)
        left, right = os.pipe()
        try:
            os.write(right, framing.encode(dict(kind='stop', payload=None)) * 2)
            with self.assertRaisesRegex(ValueError, 'Exactly one'):
                entry.StopInput(left).poll(0)
        finally:
            os.close(left); os.close(right)

    def test_stop_input_none_payload_is_still_explicit_stop(self):
        left, right = os.pipe()
        try:
            os.write(right, framing.encode(dict(kind='stop', payload=None)))
            self.assertEqual(entry.StopInput(left).poll(0), dict(requested=True, payload=None))
        finally:
            os.close(left); os.close(right)


if __name__ == '__main__':
    unittest.main()
