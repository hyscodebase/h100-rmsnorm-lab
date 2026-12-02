"""CPU-only private-file append/corruption fixtures."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import event_log as e


class EventCPU(unittest.TestCase):
    def test_call_start_is_visible_before_any_matching_end(self):
        with tempfile.TemporaryDirectory(prefix='call-log-CPU-') as directory:
            path=Path(directory)/'calls.jsonl'
            with e.EventLog(path) as log:
                log.append(dict(phase='start',function='CPU_fixture',start_monotonic_seconds=1.))
                observed=e.parse(path.read_bytes());self.assertEqual(len(observed['events']),1)
                self.assertEqual(observed['events'][0]['phase'],'start')
                log.append(dict(phase='end',function='CPU_fixture',end_monotonic_seconds=2.,status=0))
            self.assertEqual(len(e.parse(path.read_bytes())['events']),2)

    def test_existing_file_refused_and_truncated_bytes_preserved(self):
        with tempfile.TemporaryDirectory(prefix='call-log-CPU-') as directory:
            path=Path(directory)/'calls.jsonl';path.write_bytes(b'{}\n{"phase":"sta')
            with self.assertRaises(FileExistsError):e.EventLog(path)
            observed=e.parse(path.read_bytes());self.assertEqual(observed['events'],[{}])
            self.assertEqual(bytes.fromhex(observed['trailing_bytes_hex']),b'{"phase":"sta')

    def test_short_writes_complete_the_entire_frame_and_caps_refuse_more(self):
        with tempfile.TemporaryDirectory(prefix='call-log-CPU-') as directory:
            path=Path(directory)/'calls.jsonl';real_write=os.write
            with e.EventLog(path) as log:
                with mock.patch.object(e.os,'write',side_effect=lambda fd,data:real_write(fd,data[:3])):
                    log.append(dict(phase='start',function='CPU_fixture'))
                self.assertEqual(len(e.parse(path.read_bytes())['events']),1)
                log.events=e.MAX_EVENTS
                with self.assertRaisesRegex(ValueError,'bound'):log.append(dict(x=1))


if __name__=='__main__':unittest.main()
