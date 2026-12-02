"""Deterministic CPU clocks/readers; no real sampler/library/device calls."""
import types
import unittest
from unittest import mock
import sampler_core as s
import stream_contract as f


class CoreCPU(unittest.TestCase):
    def run_fake(self,*,failure_index=None,maximum_samples=512,stop_after=3,initialized=True,close_failure=False):
        clock=[10.];frames=[];closed=[];index=[0]
        def read(scheduled):
            i=index[0];index[0]+=1;clock[0]+=.1
            if i==failure_index:raise OSError('CPU-only failed observation')
            return dict(status='valid',scheduled_monotonic_seconds=scheduled,monotonic_seconds=scheduled,query_end_monotonic_seconds=clock[0])
        def close():
            closed.append(True)
            if close_failure:raise OSError('CPU-only shutdown failure')
        reader=types.SimpleNamespace(reason=None,initialized=initialized,trace=[],read=read,close=close)
        def poll(timeout):
            if index[0]>=stop_after:return dict(CPU_ONLY_STOP=True)
            clock[0]+=timeout;return None
        context=mock.patch.object(s.time,'perf_counter',side_effect=lambda:clock[0])
        with context:
            if not initialized or close_failure:
                with self.assertRaises((ValueError,OSError)):s.run_loop(reader,frames.append,poll,dict(worker_pid=123,parent_pid=122),maximum_samples=maximum_samples)
            else:s.run_loop(reader,frames.append,poll,dict(worker_pid=123,parent_pid=122),maximum_samples=maximum_samples)
        return frames,closed

    def test_ready_and_every_point_precede_successful_close(self):
        frames,closed=self.run_fake();parsed=f.parse(b''.join(f.encode(v) for v in frames))
        self.assertEqual(len(parsed['samples']),3);self.assertEqual([p['scheduled_monotonic_seconds'] for p in parsed['samples']],[10.,11.,12.])
        self.assertEqual(parsed['closed']['reason'],'requested_stop');self.assertEqual(len(closed),1)

    def test_failed_read_is_preserved_as_error_not_dropped(self):
        frames,_=self.run_fake(failure_index=1);parsed=f.parse(b''.join(f.encode(v) for v in frames))
        self.assertEqual([v['status'] for v in parsed['samples']],['valid','error','valid'])
        self.assertIn('CPU-only failed',parsed['samples'][1]['error'])

    def test_sample_cap_is_explicitly_different_from_requested_stop(self):
        frames,_=self.run_fake(maximum_samples=2,stop_after=10)
        self.assertEqual(frames[-1]['reason'],'sample_cap');self.assertEqual(frames[-1]['sample_count'],2)

    def test_uninitialized_reader_never_announces_ready(self):
        frames,closed=self.run_fake(initialized=False);self.assertEqual(frames,[]);self.assertEqual(len(closed),1)

    def test_shutdown_failure_never_announces_closed(self):
        frames,closed=self.run_fake(close_failure=True)
        self.assertTrue(frames);self.assertFalse(any(v['kind']=='closed' for v in frames));self.assertEqual(len(closed),1)

    def test_ready_write_failure_still_closes_initialized_reader(self):
        closed=[];reader=types.SimpleNamespace(reason=None,initialized=True,trace=[],close=lambda:closed.append(True))
        def fail(frame):raise OSError('CPU-only writer failure')
        with self.assertRaisesRegex(OSError,'writer failure'):
            s.run_loop(reader,fail,lambda timeout:None,dict(worker_pid=123,parent_pid=122))
        self.assertEqual(closed,[True])

    def test_parent_input_eof_is_not_an_acknowledged_requested_stop(self):
        frames=[];reader=types.SimpleNamespace(reason=None,initialized=True,trace=[],close=lambda:None)
        s.run_loop(reader,frames.append,lambda timeout:dict(input_closed=True,incomplete_command_hex='7b'),dict(worker_pid=123,parent_pid=122))
        self.assertEqual(frames[-1]['reason'],'input_closed')
        self.assertEqual(frames[-1]['stop_payload']['incomplete_command_hex'],'7b')


if __name__=='__main__':unittest.main()
