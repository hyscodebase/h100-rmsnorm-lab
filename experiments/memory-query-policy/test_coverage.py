import copy
import unittest

from query_coverage import classify


def points(profile='omit_memory_info'):
    rows=[]
    for start in (1.,2.,3.):
        row=dict(sample_profile=profile,memory_info_policy='omitted_by_design' if profile=='omit_memory_info' else 'sampled_each_query',
            monotonic_seconds=start,query_end_monotonic_seconds=start+.01,status='valid',
            utilization_percent=100.,power_watts=400.,temperature_c=36.,
            memory_used_bytes=None,memory_total_bytes=None,memory_free_bytes=None,
            function_statuses={f:0 for f in ('nvmlDeviceGetUtilizationRates','nvmlDeviceGetPowerUsage','nvmlDeviceGetTemperature')},function_envelopes=[])
        if profile=='full_scalar':row.update(memory_used_bytes=78000000000,memory_total_bytes=85000000000,memory_free_bytes=7000000000)
        rows.append(row)
    return rows


class ProfileCoverage(unittest.TestCase):
    def classify(self,rows=None,profile='omit_memory_info',life=True):
        return classify(points(profile) if rows is None else rows,0.,4.,profile,lifecycle_qualified=life)

    def test_explicit_omission_never_passes_original_memory_requirement(self):
        row=self.classify();self.assertTrue(row['common_operational_eligible']);self.assertFalse(row['original_full_field_operational_eligible'])

    def test_undeclared_omission_refused(self):
        rows=points();rows[0].pop('memory_info_policy')
        with self.assertRaisesRegex(ValueError,'policy'):self.classify(rows)

    def test_stale_or_zero_memory_is_refused(self):
        for value in (0,78000000000):
            rows=points();rows[0]['memory_used_bytes']=value
            with self.assertRaisesRegex(ValueError,'explicit null'):self.classify(rows)

    def test_profile_query_mismatch_refused(self):
        for field,value in (('function_statuses',{'nvmlDeviceGetMemoryInfo':0}),('function_envelopes',[{'function':'nvmlDeviceGetMemoryInfo'}])):
            rows=points();rows[0][field]=value
            with self.assertRaisesRegex(ValueError,'invoked'):self.classify(rows)

    def test_missing_common_field_stays_incomplete(self):
        rows=points();rows[1]['power_watts']=None
        self.assertFalse(self.classify(rows)['common_operational_eligible'])

    def test_bad_api_status_cannot_hide_behind_valid_fields(self):
        rows=points();rows[1]['function_statuses']['nvmlDeviceGetPowerUsage']=3
        self.assertFalse(self.classify(rows)['common_operational_eligible'])

    def test_gap_is_not_interpolated(self):
        rows=points();rows.pop(1)
        row=self.classify(rows);self.assertEqual(row['internal_gaps_over_1_5_seconds'],1);self.assertFalse(row['common_start_gap_coverage_complete'])

    def test_end_overrun_does_not_change_start_coverage(self):
        rows=points();rows[-1]['query_end_monotonic_seconds']=4.1
        row=self.classify(rows);self.assertTrue(row['common_start_gap_coverage_complete']);self.assertFalse(row['common_operational_eligible'])

    def test_lifecycle_never_inferred_from_points(self):
        row=self.classify(life=False);self.assertTrue(row['common_start_gap_coverage_complete']);self.assertFalse(row['common_operational_eligible'])

    def test_full_profile_memory_error_preserves_two_distinct_results(self):
        rows=points('full_scalar');rows[0].update(memory_used_bytes=None,status='partial');rows[0]['function_statuses']['nvmlDeviceGetMemoryInfo']=3
        row=self.classify(rows,'full_scalar');self.assertTrue(row['common_operational_eligible']);self.assertFalse(row['original_full_field_operational_eligible'])

    def test_unknown_profile_and_nan_refused(self):
        rows=points();rows[0]['sample_profile']='other'
        with self.assertRaises(ValueError):self.classify(rows)
        rows=points();rows[0]['monotonic_seconds']=float('nan')
        with self.assertRaises(ValueError):self.classify(rows)


if __name__=='__main__':unittest.main()
