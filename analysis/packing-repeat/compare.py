"""Offline paired temporal comparison; never imports Torch or launches GPU work."""
import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
RESULTS = 'results/packing-exact-repeat'
PIN_SHA = '55acbf1303940f62925f47b794bd7aa1c3a0e3f1b9498db36f8998195e3688ff'
sha = lambda b: hashlib.sha256(b).hexdigest()
canonical = lambda d: json.dumps(d, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def throughput_ratio(record, clock):
    """Match the registered median of two per-backend period throughputs."""
    rates = {b: [] for b in 'AB'}
    for p in record['periods']:
        duration = p[clock + '_seconds']
        if not isinstance(duration, (float, int)) or not math.isfinite(duration) or duration <= 0:
            raise ValueError('Invalid measured duration')
        if p['norm_calls'] != 728064:
            raise ValueError('Fixed B79 work differs')
        rates[p['backend']].append(p['norm_calls'] / duration)
    if any(len(v) != 2 for v in rates.values()):
        raise ValueError('Exactly two periods per backend required')
    return statistics.median(rates['B']) / statistics.median(rates['A'])


def analyze(root=ROOT):
    root = Path(root)
    out = root / RESULTS
    pin_raw = (out / 'RUN_PIN.json').read_bytes()
    if sha(pin_raw) != PIN_SHA:
        raise ValueError('Published repeat pin changed')
    pin = json.loads(pin_raw)
    inputs = {RESULTS + '/RUN_PIN.json': sha(pin_raw)}
    for name, digest in pin['controller'].items():
        if sha((root / name).read_bytes()) != digest:
            raise ValueError('Registered repeat source changed: ' + name)
        inputs[name] = digest
    plan = json.loads((root / 'experiments/packing-exact-repeat/plan.json').read_bytes())
    spec = importlib.util.spec_from_file_location('frozen_packing_repeat', root / 'experiments/packing-exact-repeat/repeat.py')
    frozen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(frozen)
    parents = {}
    for name, digest in pin['parent_records'].items():
        raw = (root / name).read_bytes()
        if sha(raw) != digest:
            raise ValueError('Frozen original record changed: ' + name)
        d = json.loads(raw)
        parents[d['pool'], d['seed']] = d
        inputs[name] = digest
    proofs = {}
    for path in sorted((out / 'transport/timing/attempts').glob('*/PARENT_COMPARISON.json')):
        receipt = json.loads((path.parent / 'receipt.json').read_bytes())
        if receipt['phase'] != 'accepted':
            raise ValueError('Published comparison is not accepted')
        check = json.loads(path.read_bytes())
        raw = (path.parent / 'downloaded/record.json').read_bytes()
        d = json.loads(raw)
        key = d['pool'], d['seed']
        if key in proofs or key not in parents:
            raise ValueError('Duplicate or unexpected repeat unit')
        parent = parents[key]
        parent_name = f'results/four-two-packing-pipeline/collected/timing/records/timing-p{key[0]}-s{key[1]}.json'
        wanted = frozen.compare(parent, d)
        if (check['cohort_id'] != plan['cohort_id'] or check['comparison'] != wanted
                or not wanted['all_matched'] or check['record_sha256'] != sha(raw)
                or check['parent_record_sha256'] != pin['parent_records'][parent_name]
                or check['parent_record_canonical_sha256'] != sha(canonical(parent))):
            raise ValueError('Stored parent matching proof differs')
        canonical_path = out / f'collected/timing/records/timing-p{key[0]}-s{key[1]}.json'
        if canonical_path.read_bytes() != raw:
            raise ValueError('Published canonical repeat differs from transport')
        proofs[key] = d
        for p in (path, path.parent / 'receipt.json', path.parent / 'downloaded/record.json', canonical_path):
            inputs[p.relative_to(root).as_posix()] = sha(p.read_bytes())
    rows = []
    for key, repeat in sorted(proofs.items()):
        row = dict(pool=key[0], seed=key[1])
        for clock in ('wall', 'cuda_event'):
            original_ratio = throughput_ratio(parents[key], clock)
            repeat_ratio = throughput_ratio(repeat, clock)
            change = repeat_ratio / original_ratio - 1
            row.update({clock + '_original_B_over_A': original_ratio,
                        clock + '_repeat_B_over_A': repeat_ratio,
                        clock + '_fractional_change': change,
                        clock + '_within_1percent': abs(change) <= plan['repeatability_tolerance_fraction']})
        row['both_clocks_within_1percent'] = row['wall_within_1percent'] and row['cuda_event_within_1percent']
        rows.append(row)
    complete = set(proofs) == set(parents) and len(parents) == 18
    passed = sum(r['both_clocks_within_1percent'] for r in rows)
    summary = dict(cohort_id=plan['cohort_id'], state='complete' if complete else 'collecting',
                   matched_closed_units=len(rows), expected_units=18, both_clocks_within_1percent_units=passed,
                   final_descriptive_tolerance_met=(passed == 18) if complete else None,
                   tolerance_fraction=plan['repeatability_tolerance_fraction'],
                   unit_of_comparison='Paired repeat/original B/A per seed and active pool; duplicate seed labels are not independent samples',
                   original_adoption_criterion_unchanged=True, input_sha256=inputs,
                   analysis_sha256=sha(Path(__file__).read_bytes()), rows=rows)
    return summary


def outputs(summary):
    stream = io.StringIO()
    names = ['pool', 'seed'] + [c + s for c in ('wall', 'cuda_event') for s in ('_original_B_over_A', '_repeat_B_over_A', '_fractional_change', '_within_1percent')] + ['both_clocks_within_1percent']
    writer = csv.DictWriter(stream, fieldnames=names, lineterminator='\n')
    writer.writeheader()
    writer.writerows(summary['rows'])
    lines = ['# Paired temporal repeat comparison', '',
             f"State: {summary['state']}; {summary['matched_closed_units']}/18 closed matching units. "
             f"Both clocks within the chosen1% fractional tolerance: {summary['both_clocks_within_1percent_units']}.", '',
             'B/A is the ratio of median per-backend calls/second over two periods each. Temporal change is (repeat B/A)/(original B/A)-1. The tolerance is descriptive; it is not a confidence interval or a new adoption rule. Same seed labels are paired repeated inputs, not extra independent samples.', '',
             'The original scientific protocol,5% criterion, pilot calibration and primary records are unchanged. This cohort reuses the original pilot; its pilot export is provenance, not new calibration GPU work. No energy, hardware-cause or whole-session-utilization inference is made.', '',
             '| Pool | Seed | Wall change % | CUDA-event change % | Both within1% |',
             '| --- | --- | --- | --- | --- |']
    for r in summary['rows']:
        lines.append(f"| {r['pool']} | {r['seed']} | {100*r['wall_fractional_change']:.5f} | {100*r['cuda_event_fractional_change']:.5f} | {r['both_clocks_within_1percent']} |")
    lines += ['', ('Final descriptive criterion: ' + str(summary['final_descriptive_tolerance_met'])) if summary['state'] == 'complete' else 'Final decision remains pending while registered units are incomplete.', '',
              'Run the original report verifier for source/build/transport/numerical/clock validation, then this analysis with --verify. This additional analyzer rechecks parent raw hashes, original matching proofs and canonical repeat bytes; it does not establish new native execution.', '']
    return {'comparison.json': json.dumps(summary, sort_keys=True, indent=2, allow_nan=False) + '\n', 'paired.csv': stream.getvalue(), 'REPORT.md': '\n'.join(lines)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    summary = analyze(args.root)
    destination = args.root / RESULTS / 'paired-comparison'
    payloads = outputs(summary)
    payloads['SHA256SUMS'] = ''.join(sha(v.encode()) + '  ' + k + '\n' for k, v in sorted(payloads.items()))
    if args.verify:
        for name, value in payloads.items():
            if (destination / name).read_bytes() != value.encode():
                raise ValueError('Comparison export differs: ' + name)
    else:
        destination.mkdir(parents=True, exist_ok=True)
        for name, value in payloads.items():
            (destination / name).write_text(value)
    print(json.dumps({k: summary[k] for k in ('state', 'matched_closed_units', 'both_clocks_within_1percent_units', 'final_descriptive_tolerance_met')}))


if __name__ == '__main__':
    main()
