"""CPU-only parser fixtures; no native call, GPU or primary eligibility change."""
import json,unittest
import call_audit as a

def raw(rows):return b''.join(json.dumps(row).encode()+b'\n' for row in rows)

class CallsCPU(unittest.TestCase):
    def test_complete_host_envelope_is_preserved_without_causal_inference(self):
        data=raw([dict(phase='start',function='nvmlCPUFixture',start_monotonic_seconds=1.),dict(phase='end',function='nvmlCPUFixture',start_monotonic_seconds=1.,end_monotonic_seconds=1.2,status=0,error=None)])
        result=a.audit_events(data);self.assertAlmostEqual(result['envelopes'][0]['host_envelope_seconds'],.2);self.assertIsNone(result['unfinished_call']);self.assertFalse(result['anomalies'])
    def test_unfinished_call_and_partial_tail_are_not_fabricated_as_zero_duration(self):
        result=a.audit_events(raw([dict(phase='start',function='nvmlCPUFixture',start_monotonic_seconds=1.)])+b'{"phase":')
        self.assertEqual(result['envelopes'],[]);self.assertEqual(result['unfinished_call']['function'],'nvmlCPUFixture');self.assertEqual(bytes.fromhex(result['trailing_bytes_hex']),b'{"phase":')
    def test_orphan_end_is_flagged_and_backwards_clock_is_refused(self):
        event=dict(phase='end',function='nvmlCPUFixture',start_monotonic_seconds=1.,end_monotonic_seconds=1.2,status=9,error='CPU fixture')
        self.assertEqual(a.audit_events(raw([event]))['anomalies'][0]['reason'],'end_without_matching_start')
        event['end_monotonic_seconds']=.5
        with self.assertRaisesRegex(ValueError,'Invalid host call end'):a.audit_events(raw([event]))

if __name__=='__main__':unittest.main()
