"""Offline analysis corruption/aggregation checks; no GPU evidence."""
import csv
import importlib.util
import json
import io
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location('repeat_analysis', Path(__file__).with_name('compare.py'))
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class ComparisonTests(unittest.TestCase):
    def test_throughput_median_is_not_ratio_of_duration_medians(self):
        r = dict(periods=[dict(backend=b, norm_calls=728064, wall_seconds=t)
                          for b, t in [('A', 1), ('B', 2), ('B', 4), ('A', 9)]])
        # Median rates: B=(1/2+1/4)/2; A=(1+1/9)/2.
        self.assertAlmostEqual(m.throughput_ratio(r, 'wall'), .675)
        r['periods'][0]['wall_seconds'] = float('nan')
        with self.assertRaises(ValueError):
            m.throughput_ratio(r, 'wall')

    def test_closed_data_agrees_with_scientific_report(self):
        summary = m.analyze()
        by_key = {(int(r['pool']), int(r['seed'])): r for r in csv.DictReader(io.StringIO((m.ROOT / m.RESULTS / 'primary.csv').read_text())) if r['complete'] == 'True'}
        self.assertEqual({(r['pool'], r['seed']) for r in summary['rows']}, set(by_key))
        for r in summary['rows']:
            base = by_key[r['pool'], r['seed']]
            self.assertAlmostEqual(r['wall_repeat_B_over_A'], float(base['wall_ratio_B_over_A']), places=14)
            self.assertAlmostEqual(r['cuda_event_repeat_B_over_A'], float(base['cuda_ratio_B_over_A']), places=14)
        if len(by_key) < 18:
            self.assertIsNone(summary['final_descriptive_tolerance_met'])
        else:
            self.assertEqual(summary['final_descriptive_tolerance_met'], all(r['both_clocks_within_1percent'] for r in summary['rows']))

    def test_source_and_matching_proof_corruption_are_rejected(self):
        summary = m.analyze()
        with tempfile.TemporaryDirectory(prefix='repeat-analysis-corruption-') as directory:
            root = Path(directory)
            for name in summary['input_sha256']:
                p = root / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes((m.ROOT / name).read_bytes())
            # Independent relocated offline reproduction, without Git/SSH/GPU.
            self.assertEqual(m.analyze(root)['rows'], summary['rows'])
            proof = next((root / m.RESULTS / 'transport/timing/attempts').glob('*/PARENT_COMPARISON.json'))
            old = proof.read_bytes()
            forged = json.loads(old)
            forged['parent_record_sha256'] = '0' * 64
            proof.write_text(json.dumps(forged))
            with self.assertRaisesRegex(ValueError, 'parent matching proof'):
                m.analyze(root)
            proof.write_bytes(old)
            (root / 'experiments/packing-exact-repeat/repeat.py').write_text('# altered')
            with self.assertRaisesRegex(ValueError, 'Registered repeat source'):
                m.analyze(root)


if __name__ == '__main__':
    unittest.main()
