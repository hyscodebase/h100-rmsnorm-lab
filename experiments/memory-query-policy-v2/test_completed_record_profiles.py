"""Whole-record schema regression for valid three-field omission samples."""
import copy
import unittest

import protocol as k


def record():
    plan=k.load_plan();samples=[]
    for profile in ('full_scalar','omit_memory_info','omit_memory_info','full_scalar'):
        sample=dict(status='valid',sample_profile=profile,memory_info_policy='sampled_each_query' if profile=='full_scalar' else 'omitted_by_design',
            monotonic_seconds=1.+len(samples),query_end_monotonic_seconds=1.01+len(samples),scheduled_monotonic_seconds=1.+len(samples),
            utilization_percent=100.,power_watts=400.,temperature_c=40.,memory_used_bytes=100 if profile=='full_scalar' else None,
            memory_total_bytes=200 if profile=='full_scalar' else None,memory_free_bytes=100 if profile=='full_scalar' else None,
            function_statuses={f:0 for f in ('nvmlDeviceGetUtilizationRates','nvmlDeviceGetPowerUsage','nvmlDeviceGetTemperature')},function_envelopes=[])
        samples.append(sample)
    periods=[dict(index=i,backend=b,replay_bursts=79,graph_replays=632,reset_calls=728064,norm_calls=728064,
                  wall_seconds=31.,cuda_event_seconds=30.9,validation={'active_pool_outputs_bit_exact':True}) for i,b in enumerate('ABBA')]
    return dict(study_id=plan['study_id'],mode='timing',pool=1,seed=8201,status='measured',gate_passed=True,supervisor_closed=True,
        validation={key:True for key in ('reference_outputs_bit_exact','active_pool_outputs_bit_exact','source_hashes_stable','source_pointers_stable','graph_topology_valid')},
        periods=periods,performance_collection=True,telemetry=dict(status='recorded',interval_seconds=1,sample_count=4,coverage_complete=False,samples=samples))


class CompletedRecordProfileCPU(unittest.TestCase):
    def check(self,r):k.validate_completed_record(k.load_plan(),r,mode='timing',pool=1,seed=8201,replay_bursts_per_period=79)

    def test_valid_three_field_omission_does_not_access_a_fourth_value(self):self.check(record())

    def test_missing_common_field_is_value_error_not_index_error(self):
        r=record();r['telemetry']['samples'][1]['power_watts']=None
        with self.assertRaises(ValueError):self.check(r)

    def test_negative_required_value_is_rejected_for_both_profiles(self):
        for i in (0,1):
            r=record();r['telemetry']['samples'][i]['temperature_c']=-1.
            with self.assertRaises(ValueError):self.check(r)

    def test_full_profile_cannot_claim_valid_missing_memory(self):
        r=record();r['telemetry']['samples'][0]['memory_used_bytes']=None
        with self.assertRaises(ValueError):self.check(r)

    def test_omission_cannot_smuggle_zero_or_stale_memory(self):
        for value in (0,100):
            r=record();r['telemetry']['samples'][1]['memory_used_bytes']=value
            with self.assertRaises(ValueError):self.check(r)


if __name__=='__main__':unittest.main()
