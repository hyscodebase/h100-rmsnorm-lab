"""CPU fixtures for cross-log tampering and unfinished-call preservation."""
import copy
import json
import unittest

from call_context import match_context


def fixture():
    envelope=dict(function='nvmlDeviceGetMemoryInfo',start_monotonic_seconds=1.,end_monotonic_seconds=1.1,status=0,error=None)
    rows=[dict(phase='start',function=envelope['function'],start_monotonic_seconds=1.),dict(phase='end',**envelope)]
    raw=b''.join(json.dumps(r).encode()+b'\n' for r in rows)
    telemetry=dict(lifecycle_receipt={'stream':{'ready':{'initialization_trace':[]}}},
        samples=[{'function_envelopes':[envelope]}],out_of_window_samples=[])
    return raw,telemetry


class CallContextCPU(unittest.TestCase):
    def test_matching_trace_and_raw_call_context(self):
        raw,telemetry=fixture();rows,retained=match_context(raw,telemetry)
        self.assertEqual(rows[0]['context'],'sample_start_inside_period');self.assertEqual(retained['unreferenced_calls'],0)

    def test_self_consistent_trace_change_cannot_hide_raw_disagreement(self):
        raw,telemetry=fixture();telemetry['samples'][0]['function_envelopes'][0]['end_monotonic_seconds']=1.2
        with self.assertRaisesRegex(ValueError,'differ from raw'):match_context(raw,telemetry)

    def test_unfinished_tail_is_preserved_without_zero_duration(self):
        raw,telemetry=fixture();pending=dict(phase='start',function='nvmlShutdown',start_monotonic_seconds=2.)
        raw+=json.dumps(pending).encode()+b'\n'+b'{"partial":'
        rows,retained=match_context(raw,telemetry)
        self.assertEqual(len(rows),1);self.assertEqual(retained['unfinished_call']['function'],'nvmlShutdown')
        self.assertEqual(retained['trailing_bytes_hex'],b'{"partial":'.hex())


if __name__=='__main__':unittest.main()
