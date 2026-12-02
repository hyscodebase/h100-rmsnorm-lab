"""Offline, read-only-by-default quality diagnostics for preserved period sensors.

--check-only (also the default) prints a small summary. Only an explicit
--output-dir writes auxiliary JSON/CSV/Markdown/SHA artifacts. The reviewed
reporter must reproduce every scientific export before any analysis is admitted.
This script neither changes frozen eligibility nor executes GPU/SSH/Git work.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT/'results/packing-midpoint-continuation'
REPORTER_SHA256 = '8c5f6c7e8694e2c167515cbbd46657423960d765ec8ecd7a7473ee72fe583f4f'
RESOURCE_FIELDS = ('utilization_percent','memory_utilization_percent','power_watts',
                   'memory_used_bytes','memory_total_bytes','memory_free_bytes',
                   'temperature_c','sm_clock_mhz')
LIMITS = [
    'Samples are rolling device observations, not independent or time-weighted full-session measurements.',
    'Only sample starts inside measured-period bounds were exported by the frozen classifier; query ends may extend beyond those bounds.',
    'Query envelopes include Python execution, GIL/OS scheduling and all included queries; they are not pure NVML-call latency and do not identify a cause.',
    'Scheduled lateness is sample start minus its intended scheduled start, not a diagnosis of GPU or host behavior.',
    'No interpolation, energy integration, DRAM-bandwidth estimate or whole-session utilization claim is made.',
    'Capture, validation, setup and between-unit gaps are outside sampled periods; missing samples do not establish GPU idleness.',
    'Resource summaries use each finite present field and state its count; absent/partial values are never filled with zero.',
    'Calling-thread CPU covers the replay loop and inter-burst bookkeeping. Process CPU also includes other process threads and can exceed wall time.',
    'Frozen scientific eligibility and coverage decisions remain unchanged; this is a descriptive sensor-quality audit.',
    'This is the paired row-size/four-versus-two packing study; grid/reset/active-byte changes are joint, with no isolated hardware cause.',
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition,message):
    if not condition: raise ValueError(message)


def number(value):
    if value is None or value == '': return None
    result = float(value)
    require(math.isfinite(result),'Nonfinite CSV value')
    return result


def stats(values):
    values = list(values)
    return dict(n=len(values),minimum=min(values) if values else None,
                median=statistics.median(values) if values else None,maximum=max(values) if values else None)


def csv_rows(data):
    return list(csv.DictReader(io.StringIO(data.decode()))) if data else []


def verified_inputs(result):
    result = Path(result).resolve()
    require(result.is_relative_to(ROOT),'Result path must be inside this checkout')
    reporter = ROOT/'experiments/packing-midpoint-continuation/report.py'
    import sys
    sys.path.insert(0,str(reporter.parent))
    require(sha(reporter.read_bytes()) == REPORTER_SHA256,'Frozen reporter source differs')
    import report
    summary,expected = report.build(root=ROOT,result=result)
    for name,data in expected.items():
        require((result/name).is_file() and (result/name).read_bytes() == data,
                'Offline scientific export verification failed: '+name)
    require(summary.get('audit_stage') == 'all','Telemetry audit requires an all-stage export, even when partial')
    sources = dict(summary=result/'summary.json',nvml=result/'nvml.csv',periods=result/'periods.csv',
                   primary=result/'primary.csv',plan=ROOT/'experiments/packing-midpoint/plan.json',
                   reporter=reporter,script=Path(__file__).resolve())
    raw = {name:path.read_bytes() for name,path in sources.items()}
    require(report.strict_json(raw['summary']) == summary,'Summary changed during offline verification')
    return summary,sources,raw


def audit_period(period,samples,unit_coverage):
    pool,seed,index,backend = int(period['pool']),int(period['seed']),int(period['index']),period['backend']
    begin,end = number(period['period_start_monotonic_seconds']),number(period['period_end_monotonic_seconds'])
    wall = number(period['wall_seconds'])
    require(begin is not None and end is not None and end > begin and wall > 0
            and math.isclose(end-begin,wall,rel_tol=1e-10,abs_tol=1e-8),'Invalid period clock bounds')
    require(backend in ('A','B'),'Unregistered backend')
    statuses = {name:0 for name in ('valid','partial','error')}
    starts,envelopes,lateness,overruns = [],[],[],[]
    resources = {name:[] for name in RESOURCE_FIELDS}
    missing = {name:0 for name in RESOURCE_FIELDS}
    missing_envelopes = missing_schedules = negative_envelopes = negative_lateness = 0
    for sample in samples:
        status = sample.get('status')
        require(status in statuses,'Unknown sample status')
        statuses[status] += 1
        start = number(sample.get('monotonic_seconds'))
        require(start is not None and begin <= start <= end,'Exported sample start is outside its period')
        starts.append(start)
        finish,scheduled = number(sample.get('query_end_monotonic_seconds')),number(sample.get('scheduled_monotonic_seconds'))
        if finish is None:
            missing_envelopes += 1
        elif finish < start:
            negative_envelopes += 1
        else:
            envelopes.append(finish-start)
            if finish > end: overruns.append(finish-end)
        if scheduled is None:
            missing_schedules += 1
        else:
            delay = start-scheduled
            lateness.append(delay)
            negative_lateness += delay < 0
        for name in RESOURCE_FIELDS:
            value = number(sample.get(name))
            if value is None: missing[name] += 1
            else: resources[name].append(value)
    require(starts == sorted(starts),'Samples are not monotonic within their period')
    gaps = [right-left for left,right in zip(starts,starts[1:])]
    thread = number(period['calling_thread_cpu_ns'])/1e9
    process = number(period['process_cpu_ns'])/1e9
    require(thread >= 0 and process >= 0,'Negative CPU envelope')
    row = dict(pool=pool,seed=seed,period=index,backend=backend,wall_seconds=wall,
        period_start_monotonic_seconds=begin,period_end_monotonic_seconds=end,
        period_start_unix_time_seconds=number(period.get('period_start_unix_time_seconds')),
        period_end_unix_time_seconds=number(period.get('period_end_unix_time_seconds')),
        sample_count=len(samples),sample_status_counts=statuses,
        first_sample_start_monotonic_seconds=starts[0] if starts else None,
        last_sample_start_monotonic_seconds=starts[-1] if starts else None,
        first_start_delay_seconds=starts[0]-begin if starts else None,
        last_start_to_period_end_seconds=end-starts[-1] if starts else None,
        internal_start_gap_seconds=stats(gaps),internal_gaps_over_1_5_seconds=sum(gap>1.5 for gap in gaps),
        query_envelope_seconds=stats(envelopes),query_envelope_missing_count=missing_envelopes,
        query_end_before_start_count=negative_envelopes,
        scheduled_lateness_seconds=stats(lateness),scheduled_lateness_missing_count=missing_schedules,
        negative_scheduled_lateness_count=negative_lateness,
        query_end_after_period_end_count=len(overruns),query_end_overrun_seconds=stats(overruns),
        maximum_query_end_overrun_seconds=max(overruns) if overruns else 0,
        resource_summary={name:stats(values) for name,values in resources.items()},resource_missing_count=missing,
        calling_thread_cpu_seconds=thread,process_cpu_seconds=process,
        calling_thread_cpu_over_wall=thread/wall,process_cpu_over_wall=process/wall,
        frozen_unit_complete_telemetry=unit_coverage)
    internals = dict(starts=starts,gaps=gaps,envelopes=envelopes,lateness=lateness,overruns=overruns,resources=resources)
    return row,internals


def aggregate(label,periods,internals):
    wall = sum(period['wall_seconds'] for period in periods)
    thread = sum(period['calling_thread_cpu_seconds'] for period in periods)
    process = sum(period['process_cpu_seconds'] for period in periods)
    def pooled(name):
        return [value for internal in internals for value in internal[name]]
    return dict(group=label,period_count=len(periods),sample_count=sum(p['sample_count'] for p in periods),
        sample_status_counts={name:sum(p['sample_status_counts'][name] for p in periods) for name in ('valid','partial','error')},
        measured_period_wall_seconds=wall,calling_thread_cpu_seconds=thread,process_cpu_seconds=process,
        calling_thread_cpu_over_wall=thread/wall if wall else None,process_cpu_over_wall=process/wall if wall else None,
        per_period_calling_thread_cpu_over_wall=stats(p['calling_thread_cpu_over_wall'] for p in periods),
        per_period_process_cpu_over_wall=stats(p['process_cpu_over_wall'] for p in periods),
        first_start_delay_seconds=stats(p['first_start_delay_seconds'] for p in periods if p['first_start_delay_seconds'] is not None),
        last_start_to_period_end_seconds=stats(p['last_start_to_period_end_seconds'] for p in periods if p['last_start_to_period_end_seconds'] is not None),
        internal_start_gap_seconds=stats(pooled('gaps')),
        internal_gaps_over_1_5_seconds=sum(p['internal_gaps_over_1_5_seconds'] for p in periods),
        periods_with_internal_gap_over_1_5_seconds=sum(p['internal_gaps_over_1_5_seconds']>0 for p in periods),
        periods_without_observations=sum(p['sample_count']==0 for p in periods),
        query_envelope_seconds=stats(pooled('envelopes')),
        query_envelope_missing_count=sum(p['query_envelope_missing_count'] for p in periods),
        query_end_before_start_count=sum(p['query_end_before_start_count'] for p in periods),
        scheduled_lateness_seconds=stats(pooled('lateness')),
        scheduled_lateness_missing_count=sum(p['scheduled_lateness_missing_count'] for p in periods),
        negative_scheduled_lateness_count=sum(p['negative_scheduled_lateness_count'] for p in periods),
        query_end_after_period_end_count=sum(p['query_end_after_period_end_count'] for p in periods),
        query_end_overrun_seconds=stats(pooled('overruns')),
        resource_summary={name:stats(value for internal in internals for value in internal['resources'][name]) for name in RESOURCE_FIELDS},
        resource_missing_count={name:sum(p['resource_missing_count'][name] for p in periods) for name in RESOURCE_FIELDS})


def analyze(result=RESULT):
    summary,sources,raw = verified_inputs(result)
    source_periods,source_samples = csv_rows(raw['periods']),csv_rows(raw['nvml'])
    primary = csv_rows(raw['primary'])
    unit_coverage = {(int(row['pool']),int(row['seed']),int(row['rows'])):row['telemetry_complete']=='True' for row in primary if row['complete']=='True'}
    by_key,period_map = {},{}
    for period in source_periods:
        key = int(period['pool']),int(period['seed']),int(period['rows']),int(period['index']),period['backend']
        require(key not in period_map,'Duplicate period key')
        period_map[key] = period;by_key[key] = []
    for sample in source_samples:
        key = int(sample['pool']),int(sample['seed']),int(sample['rows']),int(sample['period']),sample['backend']
        require(key in by_key,'Sensor sample has no admitted measured period')
        by_key[key].append(sample)
    periods,internals = [],[]
    for key,period in period_map.items():
        observed,internal = audit_period(period,by_key[key],unit_coverage[key[:3]])
        observed['rows']=int(period['rows']);observed['episode']=period['episode']
        periods.append(observed);internals.append(internal)
    groups = [aggregate('all',periods,internals)]
    for backend in ('A','B'):
        indexes = [index for index,period in enumerate(periods) if period['backend']==backend]
        groups.append(aggregate(backend,[periods[i] for i in indexes],[internals[i] for i in indexes]))
    for episode in ('original_20261201','continuation_20261202'):
        indexes=[i for i,p in enumerate(periods) if p['episode']==episode]
        groups.append(aggregate(episode,[periods[i] for i in indexes],[internals[i] for i in indexes]))
    for rows in (1024,2048):
        for backend in ('A','B'):
            indexes=[i for i,p in enumerate(periods) if p['rows']==rows and p['backend']==backend]
            groups.append(aggregate(f'm{rows}-{backend}',[periods[i] for i in indexes],[internals[i] for i in indexes]))
    require(len(periods)==summary['observed_admitted_periods'],'Audited period count differs from frozen summary')
    audit = dict(schema_version=1,study_id=summary['study_id'],dataset_state=summary['dataset_state'],
        successful_timing_units=summary['successful_timing_units'],registered_timing_units=18,
        observed_periods=len(periods),registered_periods=144,observed_samples=len(source_samples),
        source_files={name:dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(raw[name])) for name,path in sources.items()},
        source_verification='Every frozen reporter export reproduced byte-for-byte before analysis; no runtime or Git-object re-execution',
        classification='Sample-start timestamp inside each measured period; query completion can extend past period end',
        aggregate_weighting='CPU/wall uses sum CPU divided by sum measured wall; resource/quality distributions are pooled recorded values, not time weighted',
        memory_origin='memory_total/free/used are NVML Memory struct readings; they are not Torch allocator or mem_get_info totals',
        interval_seconds=1,quality_gap_reference_seconds=1.5,eligibility_unchanged=True,
        frozen_engineering_recommendations=summary['recommendations'],interpretation_limits=LIMITS,
        groups=groups,periods=periods)
    return audit,sources,raw


def flatten(value,prefix=''):
    result = {}
    for name,item in value.items():
        key = prefix+name
        if isinstance(item,dict): result.update(flatten(item,key+'_'))
        else: result[key] = item
    return result


def csv_bytes(rows):
    rows = [flatten(row) for row in rows]
    if not rows: return b''
    names = list(dict.fromkeys(name for row in rows for name in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream,fieldnames=names,lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    return stream.getvalue().encode()


def markdown(audit):
    def fmt(value): return '—' if value is None else f'{value:.6g}'
    text = '# Period NVML observation-quality audit\n\n'
    text += f"State: **{audit['dataset_state']}**; {audit['successful_timing_units']}/18 timing units, {audit['observed_periods']}/144 periods, {audit['observed_samples']} recorded samples. Partial data remains partial. Frozen eligibility is unchanged.\n\n"
    text += '| Group | Periods | Samples | Internal gaps >1.5 s | Query envelope median/max (s) | Maximum scheduled lateness (s) | Query ends past period | Calling-thread CPU/wall | Process CPU/wall |\n'
    text += '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n'
    for group in audit['groups']:
        envelope = group['query_envelope_seconds']
        text += f"| {group['group']} | {group['period_count']} | {group['sample_count']} | {group['internal_gaps_over_1_5_seconds']} | {fmt(envelope['median'])} / {fmt(envelope['maximum'])} | {fmt(group['scheduled_lateness_seconds']['maximum'])} | {group['query_end_after_period_end_count']} | {fmt(group['calling_thread_cpu_over_wall'])} | {fmt(group['process_cpu_over_wall'])} |\n"
    text += '\nA sample can have valid resource fields and still leave a long observation gap. The query envelope spans Python, scheduling and all included queries, so this audit does not identify NVML-call latency or the cause of a gap.\n\n'
    text += 'Per-period edge gaps, sample statuses, query-end overruns, optional-field counts and resource minimum/median/maximum appear in periods.csv and AUDIT.json. CPU ratios aggregate actual CPU seconds over actual measured wall seconds.\n\n'
    text += '\n'.join('- '+limit for limit in LIMITS)+'\n'
    return text.encode()


def atomic(path,data):
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.telemetry-',delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data);stream.flush();os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True);raise
    os.replace(temporary,path)


def artifact_outputs(destination,audit,sources,raw):
    destination = Path(destination).resolve()
    auxiliary_root = Path(sources['summary']).parent/'telemetry-audit'
    require(destination.is_relative_to(auxiliary_root),'Auxiliary output must reside within results/packing-midpoint/telemetry-audit; scientific exports cannot be overwritten')
    outputs = {'AUDIT.json':json.dumps(audit,indent=2,allow_nan=False).encode()+b'\n',
               'AUDIT.md':markdown(audit),'periods.csv':csv_bytes(audit['periods']),'groups.csv':csv_bytes(audit['groups'])}
    inventory = {os.path.relpath(path,destination):sha(raw[name]) for name,path in sources.items()}
    inventory.update({name:sha(data) for name,data in outputs.items()})
    outputs['SHA256SUMS'] = ''.join(digest+'  '+name+'\n' for name,digest in sorted(inventory.items())).encode()
    return destination,outputs


def write_outputs(destination,audit,sources,raw):
    destination,outputs=artifact_outputs(destination,audit,sources,raw)
    destination.mkdir(parents=True,exist_ok=True)
    for name,data in outputs.items():atomic(destination/name,data)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=RESULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check-only',action='store_true')
    mode.add_argument('--output-dir',type=Path)
    mode.add_argument('--verify-output-dir',type=Path)
    args = parser.parse_args(argv)
    try:
        audit,sources,raw = analyze(args.results)
        if args.output_dir is not None: write_outputs(args.output_dir,audit,sources,raw)
        if args.verify_output_dir is not None:
            destination,outputs=artifact_outputs(args.verify_output_dir,audit,sources,raw)
            for name,data in outputs.items():require((destination/name).read_bytes()==data,'Auxiliary telemetry export differs: '+name)
        overall = audit['groups'][0]
        print(json.dumps(dict(state=audit['dataset_state'],timing_units=audit['successful_timing_units'],
            periods=audit['observed_periods'],samples=audit['observed_samples'],
            query_envelope_seconds=overall['query_envelope_seconds'],
            scheduled_lateness_seconds=overall['scheduled_lateness_seconds'],
            internal_gaps_over_1_5_seconds=overall['internal_gaps_over_1_5_seconds'],
            query_end_after_period_end_count=overall['query_end_after_period_end_count'],
            calling_thread_cpu_over_wall=overall['calling_thread_cpu_over_wall'],
            process_cpu_over_wall=overall['process_cpu_over_wall'],written=args.output_dir is not None),sort_keys=True))
        return 0
    except (ValueError,KeyError,TypeError,OSError) as exc:
        print(type(exc).__name__+': '+str(exc),file=__import__('sys').stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
