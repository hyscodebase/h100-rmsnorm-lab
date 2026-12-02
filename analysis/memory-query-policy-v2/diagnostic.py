"""Offline descriptive method, resource, burst and lifecycle inventory.

Reproduces every scientific export before reading admitted units. No launch,
sensor query, exclusion, criterion change or causal mechanism inference.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
PREFIX = 'results/memory-query-policy-v2'
BASE = ROOT / PREFIX
sys.path.insert(0, str(ROOT / 'experiments/memory-query-policy-v2'))
import report

FIELDS = ('utilization_percent', 'memory_utilization_percent', 'memory_used_bytes',
          'memory_total_bytes', 'memory_free_bytes', 'power_watts', 'temperature_c', 'sm_clock_mhz')
sha = lambda raw: hashlib.sha256(raw).hexdigest()


def stats(values):
    values = sorted(values)
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in values):
        raise ValueError('Finite numeric observations required')
    return dict(n=len(values), minimum=values[0] if values else None,
                median=statistics.median(values) if values else None,
                p95_nearest_rank=values[math.ceil(.95 * len(values)) - 1] if values else None,
                maximum=values[-1] if values else None)


def csv_bytes(rows):
    if not rows:
        return b''
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def verified_snapshot():
    summary, exports = report.build(root=ROOT)
    for name, raw in exports.items():
        if (BASE / name).read_bytes() != raw:
            raise ValueError('Scientific export differs: ' + name)
    records = []
    for name, digest in summary['inputs_sha256'].items():
        if not name.startswith(PREFIX + '/collected/timing/records/'):
            continue
        raw = (ROOT / name).read_bytes()
        if sha(raw) != digest:
            raise ValueError('Closed unit changed')
        record = json.loads(raw)
        if record['status'] != 'measured' or record['supervisor_closed'] is not True:
            raise ValueError('Only admitted measured units may enter this analysis')
        records.append(record)
    if len(records) != summary['successful_timing_units']:
        raise ValueError('Admitted unit count differs')
    return summary, records


def build():
    summary, records = verified_snapshot()
    period_rows, burst_rows, lifecycle_rows, observations = [], [], [], []
    for record in records:
        for period in record['periods']:
            telemetry = period['telemetry']
            begin, end = (period[n] for n in ('period_start_monotonic_seconds', 'period_end_monotonic_seconds'))
            closed = telemetry['lifecycle_receipt']['stream']['closed']
            ready = telemetry['lifecycle_receipt']['stream']['ready']
            row = dict(seed=record['seed'], pool=record['pool'], period=period['index'],
                       backend=period['backend'], method=telemetry['method'],profile=telemetry['profile'],memory_info_policy=telemetry['memory_info_policy'],
                       common_start_gap_coverage_complete=telemetry['common_start_gap_coverage_complete'],
                       common_operational_eligible=telemetry['common_operational_eligible'],
                       legacy_start_coverage_complete=telemetry['legacy_start_coverage_complete'],
                       lifecycle_qualified=telemetry['lifecycle_qualified'],
                       strict_operational_eligible=telemetry['strict_operational_eligible'],
                       query_end_overrun_count=telemetry['query_end_overrun_count'],
                       query_end_missing_count=telemetry['query_end_missing_count'],
                       internal_gaps_over_1_5_seconds=telemetry['internal_gaps_over_1_5_seconds'],
                       sample_count=telemetry['sample_count'], valid_count=telemetry['valid_count'],
                       out_of_window_count=len(telemetry['out_of_window_samples']),
                       wall_seconds=period['wall_seconds'], cuda_event_seconds=period['cuda_event_seconds'],
                       replay_calling_thread_cpu_seconds=period['calling_thread_cpu_ns'] / 1e9,
                       replay_parent_process_cpu_seconds=period['process_cpu_ns'] / 1e9,
                       sampler_loop_thread_cpu_seconds=closed['sampler_loop_thread_cpu_ns'] / 1e9,
                       sampler_loop_owning_process_cpu_seconds=closed['sampler_loop_process_cpu_ns'] / 1e9,
                       ready_before_period_seconds=begin-ready['ready_monotonic_seconds'],
                       orderly_closed_after_period_seconds=closed['finished_monotonic_seconds']-end,
                       close_reason=closed['reason'])
            period_rows.append(row)
            observations.append((row, telemetry['samples']))
            bursts = period['bursts']
            count=summary['calibration']['replay_bursts_per_period']
            if len(bursts) != count or period['replay_bursts'] != count or period['graph_replays'] != count*8:
                raise ValueError('Pilot-frozen work differs')
            previous = begin
            for index, burst in enumerate(bursts):
                left, right, event = (burst[n] for n in ('start_monotonic_seconds', 'end_monotonic_seconds', 'cuda_event_seconds'))
                if not (burst['index'] == index and burst['graph_replays'] == 8
                        and previous <= left < right <= end and event > 0):
                    raise ValueError('Ordered R8 burst differs')
                burst_rows.append(dict(seed=record['seed'], pool=record['pool'], period=period['index'],
                    backend=period['backend'], burst=index, wall_envelope_seconds=right-left,
                    cuda_event_seconds=event, wall_minus_event_seconds=right-left-event,
                    preceding_gap_seconds=left-previous))
                previous = right
            if not math.isclose(sum(b['cuda_event_seconds'] for b in bursts), period['cuda_event_seconds'], rel_tol=1e-12, abs_tol=1e-9):
                raise ValueError('Burst and period event sums differ')
        life = {n:datetime.fromisoformat(record[n]).timestamp() for n in ('started_utc', 'finished_utc', 'supervisor_closed_utc')}
        if not life['started_utc'] <= life['finished_utc'] <= life['supervisor_closed_utc']:
            raise ValueError('Lifecycle chronology differs')
        lifecycle_rows.append(dict(seed=record['seed'], pool=record['pool'], **life,
            worker_record_seconds=life['finished_utc']-life['started_utc'],
            measured_wall_seconds=sum(p['wall_seconds'] for p in record['periods']),
            measured_cuda_event_seconds=sum(p['cuda_event_seconds'] for p in record['periods'])))
    groups = []
    for backend in ('A', 'B'):
        selected = [(r, points) for r, points in observations if r['backend'] == backend]
        rows = [r for r, _ in selected]
        points = [p for _, pts in selected for p in pts]
        envelopes = [p['query_end_monotonic_seconds']-p['monotonic_seconds'] for p in points
                     if type(p.get('query_end_monotonic_seconds')) in (int, float)]
        wall = sum(r['wall_seconds'] for r in rows)
        groups.append(dict(backend=backend, method='independent_process',
            profile='full_scalar' if backend=='A' else 'omit_memory_info',
            common_complete_periods=sum(r['common_start_gap_coverage_complete'] for r in rows),
            common_operational_periods=sum(r['common_operational_eligible'] for r in rows),
            periods=len(rows), legacy_complete_periods=sum(r['legacy_start_coverage_complete'] for r in rows),
            lifecycle_qualified_periods=sum(r['lifecycle_qualified'] for r in rows),
            strict_eligible_periods=sum(r['strict_operational_eligible'] for r in rows),
            periods_with_internal_gaps=sum(r['internal_gaps_over_1_5_seconds'] > 0 for r in rows),
            internal_gaps_over_1_5_seconds=sum(r['internal_gaps_over_1_5_seconds'] for r in rows),
            query_end_overruns=sum(r['query_end_overrun_count'] for r in rows),
            valid_points=sum(r['valid_count'] for r in rows), point_status_counts={s:sum(p['status'] == s for p in points) for s in ('valid', 'partial', 'error')},
            query_envelope_seconds=stats(envelopes),
            resources={f:stats(p[f] for p in points if p.get(f) is not None) for f in FIELDS},
            resource_missing_counts={f:sum(p.get(f) is None for p in points) for f in FIELDS},
            measured_wall_seconds=wall,
            replay_calling_thread_cpu_over_wall=sum(r['replay_calling_thread_cpu_seconds'] for r in rows)/wall if wall else None,
            replay_parent_process_cpu_over_wall=sum(r['replay_parent_process_cpu_seconds'] for r in rows)/wall if wall else None,
            sampler_loop_thread_cpu_seconds=sum(r['sampler_loop_thread_cpu_seconds'] for r in rows),
            sampler_loop_owning_process_cpu_seconds=sum(r['sampler_loop_owning_process_cpu_seconds'] for r in rows)))
    inventory = dict(dataset_state=summary['dataset_state'], successful_timing_units=len(records),
        periods=len(period_rows), R8_bursts=len(burst_rows), measured_cuda_event_seconds=sum(r['cuda_event_seconds'] for r in period_rows),
        groups=groups, recommendations=summary['recommendations'],
        scope='Post-hoc descriptive inventory; all admitted periods/bursts retained. No threshold tuning, outlier exclusion, population CI, isolated hardware/API mechanism, total CPU-saving or energy claim.',
        cpu_scope='Both replay parent counters exclude their separate reader processes. Reader-loop and whole-owning-process-at-close counters remain separate; these do not establish total sampler/driver CPU costs or energy savings.',
        resource_scope='Finite present recorded values with missing counts; no zero fill, interpolation or time-weighted/whole-session utilization. NVML memory differs from Torch allocator totals. Point power is not energy.',
        burst_scope='Host monotonic envelopes minus CUDA events span different clocks and bookkeeping. Serial bursts are not independent experimental units.',
        inputs_sha256=summary['inputs_sha256'], summary_sha256=sha((BASE/'summary.json').read_bytes()),
        analysis_sha256=sha(Path(__file__).read_bytes()))
    prose = '# Full/omitted-memory query policy inventory\n\n'
    prose += f"State: **{inventory['dataset_state']}**; {len(records)}/18 closed units, {len(period_rows)}/72 periods, {len(burst_rows)} R8 bursts.\n\n"
    prose += '| Profile | Periods | Original full-field passes | Lifecycle passes | Original strict passes | Internal gaps >1.5s | Query-end overruns | Valid profile points |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for g in groups:
        prose += f"| {g['profile']} | {g['periods']} | {g['legacy_complete_periods']} | {g['lifecycle_qualified_periods']} | {g['strict_eligible_periods']} | {g['internal_gaps_over_1_5_seconds']} | {g['query_end_overruns']} | {g['valid_points']} |\n"
    prose += '\n' + '\n\n'.join(inventory[k] for k in ('scope', 'cpu_scope', 'resource_scope', 'burst_scope')) + '\n'
    prose += '\nAll 18 paired wall/event rates remain in primary.csv. The table preserves original full-memory decisions, which cannot pass omission B. Common three-field start/operational counts are separately retained per period and group in inventory.json/periods.csv; the narrower all36 B common-field and all18 paired-rate criterion remains authoritative. Omitted memory is explicit null, not zero-filled or cached.\n'
    outputs = {'inventory.json':json.dumps(inventory, indent=2, sort_keys=True).encode()+b'\n',
        'periods.csv':csv_bytes(period_rows), 'bursts.csv':csv_bytes(burst_rows),
        'lifecycle.csv':csv_bytes(sorted(lifecycle_rows, key=lambda r:r['started_utc'])), 'README.md':prose.encode()}
    outputs['SHA256SUMS'] = ''.join(sha(raw)+'  '+n+'\n' for n, raw in sorted(outputs.items())).encode()
    return outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    outputs=build(); destination=BASE/'diagnostic-audit'
    if args.verify:
        for name,raw in outputs.items():
            if (destination/name).read_bytes()!=raw:raise ValueError('Diagnostic export differs: '+name)
    else:
        destination.mkdir(exist_ok=True)
        for name,raw in outputs.items():(destination/name).write_bytes(raw)
    inventory=json.loads(outputs['inventory.json'])
    print(json.dumps({k:inventory[k] for k in ('dataset_state','successful_timing_units','periods','R8_bursts','measured_cuda_event_seconds')}))


if __name__=='__main__':main()
