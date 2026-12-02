"""CPU-only fabricated frames: lifecycle/coverage are distinct admission gates."""
import copy
import hashlib
import unittest

import sampler_metrics as metrics
import stream_contract as framing


def fixture(method='independent_process'):
    identity = dict(method=method, sample_profile='full_scalar', source_sha256='a'*64, pipeline_pin_sha256='b'*64, worker_pid=123, parent_pid=122)
    frames = [dict(identity, kind='ready', schema_version=1, status='initialized', ready_monotonic_seconds=9.)]
    for index, clock in enumerate((10.1, 11.1, 12.1)):
        frames.append(dict(kind='sample', index=index, sample=dict(status='valid',sample_profile='full_scalar',memory_info_policy='sampled_each_query',function_statuses={f:0 for f in ('nvmlDeviceGetUtilizationRates','nvmlDeviceGetPowerUsage','nvmlDeviceGetTemperature')}, monotonic_seconds=clock,
            query_end_monotonic_seconds=clock+.01, utilization_percent=100, power_watts=300,
            memory_used_bytes=100, temperature_c=40)))
    frames.append(dict(kind='closed', sample_count=3, reason='requested_stop', finished_monotonic_seconds=13.1))
    raw = b''.join(framing.encode(frame) for frame in frames)
    receipt = dict(trace_sha256=hashlib.sha256(raw).hexdigest(), stream_complete=True,
                   returncode=0, forced_kill=False, child_waited=True, thread_alive=False, error=None)
    return frames, raw, receipt, identity


class MetricsCPU(unittest.TestCase):
    def test_complete_process_and_thread_are_eligible_only_as_fabricated_fixtures(self):
        for method in ('independent_process', 'same_process_thread'):
            _, raw, receipt, identity = fixture(method)
            self.assertTrue(metrics.classify(raw, receipt, 10., 13., identity)['strict_operational_eligible'])

    def test_closed_frame_cannot_hide_forced_kill_unwaited_child_or_live_thread(self):
        for method, changes in (('independent_process', {'forced_kill': True}),
                                ('independent_process', {'child_waited': False}),
                                ('independent_process', {'returncode': -9}),
                                ('same_process_thread', {'thread_alive': True})):
            _, raw, receipt, identity = fixture(method); receipt.update(changes)
            observed = metrics.classify(raw, receipt, 10., 13., identity)
            self.assertTrue(observed['legacy_start_coverage_complete'])
            self.assertFalse(observed['lifecycle_qualified'])
            self.assertFalse(observed['strict_operational_eligible'])

    def test_end_overrun_is_an_additional_guard_not_rewritten_start_coverage(self):
        frames, _, receipt, identity = fixture(); frames[-2]['sample']['query_end_monotonic_seconds'] = 13.2
        raw = b''.join(framing.encode(frame) for frame in frames); receipt['trace_sha256'] = hashlib.sha256(raw).hexdigest()
        observed = metrics.classify(raw, receipt, 10., 13., identity)
        self.assertTrue(observed['coverage_complete']); self.assertFalse(observed['strict_operational_eligible'])
        self.assertEqual(observed['query_end_overrun_count'], 1)

    def test_missing_valid_fields_never_get_filled_with_zero(self):
        frames, _, receipt, identity = fixture(); frames[2]['sample'].pop('power_watts')
        raw = b''.join(framing.encode(frame) for frame in frames); receipt['trace_sha256'] = hashlib.sha256(raw).hexdigest()
        observed = metrics.classify(raw, receipt, 10., 13., identity)
        self.assertEqual(observed['valid_count'], 3); self.assertEqual(observed['valid_required_fields_count'], 2)
        self.assertFalse(observed['legacy_start_coverage_complete'])

    def test_eof_close_frame_does_not_qualify_a_stream(self):
        frames,_,receipt,identity=fixture();frames[-1]['reason']='input_closed'
        raw=b''.join(framing.encode(frame) for frame in frames);receipt['trace_sha256']=hashlib.sha256(raw).hexdigest()
        observed=metrics.classify(raw,receipt,10.,13.,identity)
        self.assertTrue(observed['legacy_start_coverage_complete'])
        self.assertFalse(observed['lifecycle_qualified'])

    def test_source_identity_hash_and_ready_clock_are_required(self):
        frames, raw, receipt, identity = fixture()
        for changes in ({'source_sha256': 'c'*64}, {'pipeline_pin_sha256': 'c'*64}, {'worker_pid': 9}):
            wrong = dict(identity, **changes)
            self.assertFalse(metrics.classify(raw, receipt, 10., 13., wrong)['lifecycle_qualified'])
        wrong = dict(receipt, trace_sha256='0'*64)
        self.assertFalse(metrics.classify(raw, wrong, 10., 13., identity)['lifecycle_qualified'])
        frames[0]['ready_monotonic_seconds'] = 10.2
        raw = b''.join(framing.encode(frame) for frame in frames); receipt['trace_sha256'] = hashlib.sha256(raw).hexdigest()
        self.assertFalse(metrics.classify(raw, receipt, 10., 13., identity)['lifecycle_qualified'])


if __name__ == '__main__':
    unittest.main()
