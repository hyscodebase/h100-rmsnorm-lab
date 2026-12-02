"""CPU fabricated sensor rows: paired row-size joins and incomplete fields."""
import csv
import importlib.util
import io
from pathlib import Path
import sys
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PATH = ROOT / 'experiments/packing-current-c-rows/telemetry_audit.py'
spec = importlib.util.spec_from_file_location('row_sensor_audit_under_test', PATH)
sensor = importlib.util.module_from_spec(spec); spec.loader.exec_module(sensor)


def csv_bytes(rows):
    out = io.StringIO(); writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader(); writer.writerows(rows); return out.getvalue().encode()


def fixture():
    periods, samples, primary = [], [], []
    for size, start in ((512, 100.), (2048, 200.)):
        periods.append(dict(pool=1, seed=8401, rows=size, index=0, backend='A', wall_seconds=2.,
            period_start_monotonic_seconds=start, period_end_monotonic_seconds=start+2,
            calling_thread_cpu_ns=1000000, process_cpu_ns=2000000))
        samples.append(dict(pool=1, seed=8401, rows=size, period=0, backend='A', status='valid',
            monotonic_seconds=start+1.9, query_end_monotonic_seconds=start+2.1,
            scheduled_monotonic_seconds=start+1., utilization_percent=100, power_watts='',
            memory_used_bytes=1234, temperature_c=42))
        primary.append(dict(pool=1, seed=8401, rows=size, complete=True, telemetry_complete=size==512))
    summary = dict(study_id='CPU_ONLY_SYNTHETIC', dataset_state='collecting', successful_timing_units=1,
                   observed_admitted_periods=2, recommendations=[])
    raw = dict(periods=csv_bytes(periods), nvml=csv_bytes(samples), primary=csv_bytes(primary))
    sources = {n: ROOT / ('results/packing-current-c-rows/' + n + '.csv') for n in raw}
    return summary, sources, raw


class RowSensorsCPU(unittest.TestCase):
    def test_same_seed_pool_backend_index_at_two_sizes_stay_separate(self):
        with mock.patch.object(sensor, 'verified_inputs', return_value=fixture()):
            audit, _, _ = sensor.analyze()
        by_size = {p['rows']: p for p in audit['periods']}
        self.assertTrue(by_size[512]['frozen_unit_complete_telemetry'])
        self.assertFalse(by_size[2048]['frozen_unit_complete_telemetry'])
        self.assertEqual(audit['registered_periods'], 144)
        groups={g['group']:g for g in audit['groups']}
        self.assertIn('m512-A',groups)
        self.assertNotIn('m768-A',groups)
        self.assertEqual(groups['m512-A']['sample_count'],1)
        self.assertEqual(audit['groups'][0]['query_end_after_period_end_count'], 2)
        self.assertEqual(audit['groups'][0]['resource_summary']['power_watts']['n'], 0)
        self.assertIsNone(audit['groups'][0]['resource_summary']['power_watts']['median'])
        self.assertEqual(audit['groups'][0]['resource_missing_count']['power_watts'], 2)

    def test_sensor_without_matching_row_size_period_is_rejected(self):
        summary, sources, raw = fixture()
        rows = sensor.csv_rows(raw['nvml']); rows[0]['rows'] = '1024'; raw['nvml'] = csv_bytes(rows)
        with mock.patch.object(sensor, 'verified_inputs', return_value=(summary, sources, raw)):
            with self.assertRaisesRegex(ValueError, 'no admitted measured period'):
                sensor.analyze()


if __name__ == '__main__':
    unittest.main()
