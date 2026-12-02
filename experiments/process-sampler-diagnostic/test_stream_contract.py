"""CPU-only fabricated IPC bytes; no child process/NVML/GPU evidence."""
import copy
import json
from pathlib import Path
import unittest
import stream_contract as c


def frames():
    return [dict(kind='ready',schema_version=1,worker_pid=123,parent_pid=122),
        dict(kind='sample',index=0,sample=dict(status='partial',monotonic_seconds=10.,query_end_monotonic_seconds=10.2,errors={'sensor':'CPU fixture'})),
        dict(kind='sample',index=1,sample=dict(status='valid',monotonic_seconds=11.,query_end_monotonic_seconds=11.1)),
        dict(kind='closed',sample_count=2,reason='requested_stop')]


def raw(values):return b''.join(c.encode(v) for v in values)


class StreamCPU(unittest.TestCase):
    def test_draft_guard_refuses_before_any_runtime(self):
        plan=json.loads(Path(__file__).with_name('plan.json').read_bytes());plan['registered']=False
        with self.assertRaisesRegex(ValueError,'registered=false'):c.require_registered(plan)
        plan['registered']=True
        with self.assertRaisesRegex(ValueError,'no implemented'):c.require_registered(plan)

    def test_partial_observation_is_retained_in_a_closed_stream(self):
        result=c.parse(raw(frames()))
        self.assertTrue(result['stream_complete']);self.assertEqual(len(result['samples']),2)
        self.assertEqual(result['samples'][0]['status'],'partial')
        self.assertEqual(result['samples'][0]['errors'],{'sensor':'CPU fixture'})
        # Stream completion alone does not qualify resource fields or coverage.

    def test_truncated_tail_is_preserved_only_as_explicit_partial_evidence(self):
        prefix=raw(frames()[:-1]);tail=b'{"kind":"closed"'
        with self.assertRaisesRegex(ValueError,'Truncated'):c.parse(prefix+tail)
        result=c.parse(prefix+tail,require_closed=False)
        self.assertFalse(result['stream_complete']);self.assertEqual(bytes.fromhex(result['trailing_bytes_hex']),tail)
        self.assertEqual(len(result['samples']),2)

    def test_absent_close_is_not_complete(self):
        b=raw(frames()[:-1])
        with self.assertRaisesRegex(ValueError,'never closed'):c.parse(b)
        self.assertFalse(c.parse(b,require_closed=False)['stream_complete'])

    def test_sequence_count_clock_pid_and_terminal_corruption_are_rejected(self):
        for kind in ('sequence','count','clock','pid','boolean_version','after_close','duplicate_ready','sample_status'):
            f=frames()
            if kind=='sequence':f[2]['index']=0
            elif kind=='count':f[-1]['sample_count']=3
            elif kind=='clock':f[2]['sample']['monotonic_seconds']=9.
            elif kind=='pid':f[0]['worker_pid']=True
            elif kind=='boolean_version':f[0]['schema_version']=True
            elif kind=='after_close':f.append(copy.deepcopy(f[1]))
            elif kind=='duplicate_ready':f.insert(1,copy.deepcopy(f[0]))
            else:f[1]['sample'].pop('status')
            with self.subTest(kind=kind),self.assertRaises(ValueError):c.parse(raw(f))

    def test_duplicate_keys_and_nonfinite_numbers_are_rejected(self):
        for b in (b'{"x":1,"x":2}',b'{"x":NaN}',b'{"x":Infinity}',b'{"x":1e999}'):
            with self.assertRaises(ValueError):c.strict_json(b)
        with self.assertRaises(ValueError):c.encode(dict(x=float('nan')))

    def test_byte_and_frame_bounds_are_enforced(self):
        with self.assertRaisesRegex(ValueError,'Oversized'):c.encode(dict(payload='x'*c.MAX_LINE))
        with self.assertRaisesRegex(ValueError,'byte bound'):c.parse(b'x'*(c.MAX_BYTES+1))
        with self.assertRaisesRegex(ValueError,'frame bound'):c.parse(b'{}\n'*(c.MAX_SAMPLES+3))


if __name__=='__main__':unittest.main()
