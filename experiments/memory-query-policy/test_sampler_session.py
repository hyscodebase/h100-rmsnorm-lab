"""CPU fake-reader integration with real thread/files, never native/GPU work."""
import hashlib
from pathlib import Path
import tempfile
import time
import types
import unittest
from unittest import mock

import sampler_session as session
import thread_adapter


class SessionCPU(unittest.TestCase):
    def test_fresh_output_bound_private_root_cannot_reuse_existing_data(self):
        with tempfile.TemporaryDirectory() as directory,mock.patch.object(session,'PRIVATE_BASE',Path(directory)):
            root=session.create_private_root('/CPU_ONLY_SOURCE/record.json')
            self.assertEqual(root,session.checked_private_root('/CPU_ONLY_SOURCE/record.json'))
            self.assertNotEqual(root,session.private_root_path('/CPU_ONLY_SOURCE/other.json'))
            with self.assertRaises(FileExistsError):session.create_private_root('/CPU_ONLY_SOURCE/record.json')
    def test_private_root_refuses_permissive_modes_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory,mock.patch.object(session,'PRIVATE_BASE',Path(directory)):
            root=session.private_root_path('/CPU_ONLY_SOURCE/record.json');root.mkdir(mode=0o755)
            with self.assertRaisesRegex(ValueError,'identity/mode'):session.checked_private_root('/CPU_ONLY_SOURCE/record.json')
            root.rmdir();target=Path(directory)/'outside';target.mkdir(mode=0o700);root.symlink_to(target,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,'identity/mode'):session.checked_private_root('/CPU_ONLY_SOURCE/record.json')

    def test_refused_capability_precedes_output_or_adapter_creation(self):
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(session, 'ThreadSampler') as thread:
            def refuse(): raise ValueError('CPU guard refusal')
            with self.assertRaisesRegex(ValueError, 'CPU guard'):
                session.Session('same_process_thread', 'CPU-only', Path(directory)/'never', 'CPU-only', {},
                    pipeline_pin='CPU_ONLY_NOT_EXECUTED', pipeline_pin_sha256='a'*64, expected_source_sha256='b'*64,
                    lock_fd=0, require_capability=refuse, assert_supervised_worker=lambda:None, assert_retained_lock=lambda:None)
            thread.assert_not_called(); self.assertFalse((Path(directory)/'never').exists())

    def test_real_thread_stop_retains_every_raw_file_with_fake_reader(self):
        def fake(*args, **kwargs):
            def read(scheduled):
                now=time.perf_counter()
                return dict(status='partial',sample_profile='full_scalar',memory_info_policy='sampled_each_query', monotonic_seconds=now, query_end_monotonic_seconds=now,
                            scheduled_monotonic_seconds=scheduled, errors={'CPU_ONLY':'fabricated'})
            return types.SimpleNamespace(initialized=True, reason=None, trace=[], read=read, close=lambda:None)
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(thread_adapter,'NvmlReader',side_effect=fake):
            artifacts={}; sampler=session.Session('same_process_thread','CPU-only',Path(directory)/'run','CPU-thread',artifacts,
                pipeline_pin='CPU_ONLY_NOT_EXECUTED',pipeline_pin_sha256='a'*64,
                expected_source_sha256=hashlib.sha256(Path(thread_adapter.__file__).read_bytes()).hexdigest(),lock_fd=0,
                require_capability=lambda:None,assert_supervised_worker=lambda:None,assert_retained_lock=lambda:None)
            self.addCleanup(sampler.close); sampler.start(); begin=time.perf_counter(); end=time.perf_counter()
            result=sampler.finish(begin,end)
            self.assertTrue(result['lifecycle_qualified']);self.assertFalse(result['strict_operational_eligible'])
            self.assertIn('sampler-CPU-thread-snapshot-trace.jsonl',artifacts)
            for entry in result['raw_files'].values():
                self.assertEqual(hashlib.sha256(artifacts[entry['artifact']]).hexdigest(),entry['sha256'])
            self.assertIs(sampler.finish(begin,end),result)


if __name__ == '__main__': unittest.main()
