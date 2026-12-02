"""Post-hoc burst-clock inventory; does not alter primary measurements."""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics

ROOT=Path(__file__).resolve().parents[2]
BASE='results/packing-current-c-rows'
sha=lambda raw:hashlib.sha256(raw).hexdigest()


def summarize_period(record,period,fixed_work):
    rows=period['rows'];count=fixed_work[rows]
    bursts=period['bursts']
    if len(bursts)!=count or period['replay_bursts']!=count or period['graph_replays']!=8*count:
        raise ValueError('Frozen per-size work differs')
    begin,end=period['period_start_monotonic_seconds'],period['period_end_monotonic_seconds']
    if not all(math.isfinite(v) for v in (begin,end)) or begin>=end:
        raise ValueError('Invalid period clock bounds')
    previous=begin;raw_rows=[]
    key=dict(pool=record['pool'],seed=record['seed'],rows=rows,period=period['index'],backend=period['backend'])
    for index,b in enumerate(bursts):
        left,right,event=b['start_monotonic_seconds'],b['end_monotonic_seconds'],b['cuda_event_seconds']
        if (b['index']!=index or b['graph_replays']!=8 or not all(math.isfinite(v) for v in (left,right,event))
                or not previous<=left<right<=end or event<=0):raise ValueError('Invalid ordered R8 trace')
        raw_rows.append(dict(**key,burst=index,wall_envelope_seconds=right-left,cuda_event_seconds=event,
            wall_minus_event_seconds=right-left-event,preceding_gap_seconds=left-previous,
            start_monotonic_seconds=left,end_monotonic_seconds=right))
        previous=right
    total_event=sum(b['cuda_event_seconds'] for b in bursts)
    if not math.isclose(total_event,period['cuda_event_seconds'],rel_tol=1e-12,abs_tol=1e-9):
        raise ValueError('Burst events disagree with the measured period')
    if not math.isclose(end-begin,period['wall_seconds'],rel_tol=1e-10,abs_tol=1e-8):
        raise ValueError('Period wall duration disagrees with bounds')
    stats={}
    for metric in ('wall_envelope_seconds','cuda_event_seconds','wall_minus_event_seconds','preceding_gap_seconds'):
        values=sorted(b[metric] for b in raw_rows)
        stats.update({metric+'_min':values[0],metric+'_median':statistics.median(values),
            metric+'_p95_nearest_rank':values[math.ceil(.95*len(values))-1],metric+'_max':values[-1]})
    return dict(**key,bursts=count,period_wall_seconds=end-begin,total_cuda_event_seconds=total_event,
        outside_recorded_burst_envelopes_seconds=end-begin-sum(b['wall_envelope_seconds'] for b in raw_rows),
        trailing_gap_seconds=end-previous,**stats),raw_rows


def csv_text(rows):
    if not rows:return ''
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(rows);return stream.getvalue()


def build(root=ROOT):
    root=Path(root);base=root/BASE;raw=(base/'summary.json').read_bytes();summary=json.loads(raw)
    inputs={BASE+'/summary.json':sha(raw)}
    # The authoritative scientific reporter is run separately. This snapshot
    # verifies its complete retained input inventory without touching live state.
    for name,digest in summary['inputs_sha256'].items():
        if sha((root/name).read_bytes())!=digest:raise ValueError('Scientific snapshot input changed: '+name)
        inputs[name]=digest
    periods,bursts=[],[]
    for name in sorted(inputs):
        if not name.startswith(BASE+'/collected/timing/records/') or not name.endswith('.json'):continue
        record=json.loads((root/name).read_bytes())
        if record['status']!='measured' or record['supervisor_closed'] is not True:continue
        for p in record['periods']:
            row,raw_rows=summarize_period(record,p,{int(k):v for k,v in summary['calibration']['replay_bursts_by_rows'].items()});periods.append(row);bursts.extend(raw_rows)
    inventory=dict(scope='Post-hoc raw clock envelopes only; serial bursts are not independent samples. No timing exclusion, primary-estimate change, hardware-cause, energy or whole-session-utilization claim.',
        dataset_state=summary['dataset_state'],closed_timing_units=summary['successful_timing_units'],
        periods=len(periods),bursts=len(bursts),quantile_rule='Nearest-rank95percent, descriptive only',
        wall_event_scope='Monotonic host burst envelope minus CUDA-event duration spans different clocks and bookkeeping; it does not isolate a driver or CPU cause',
        all_bursts_retained=True,input_sha256=inputs,analysis_sha256=sha(Path(__file__).read_bytes()))
    prose='# Burst-level clock inventory\n\n'+inventory['scope']+'\n\n'
    prose+=f"Closed units:{inventory['closed_timing_units']}/18; periods:{len(periods)}; R8 bursts:{len(bursts)}. Every raw burst is listed in bursts.csv. periods.csv lists min/median/nearest-rank95percent/max and time outside recorded burst envelopes. No initial/slow/outlying burst is discarded.\n\n"
    prose+=inventory['wall_event_scope']+'. Capture, validation and transport remain outside these measured intervals. Constant allocation does not imply constant active bytes or HBM traffic.\n'
    return {'inventory.json':json.dumps(inventory,indent=2,sort_keys=True)+'\n','bursts.csv':csv_text(bursts),'periods.csv':csv_text(periods),'README.md':prose}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    outputs=build();outputs['SHA256SUMS']=''.join(sha(v.encode())+'  '+n+'\n' for n,v in sorted(outputs.items()))
    target=ROOT/BASE/'burst-audit'
    if args.verify:
        for name,value in outputs.items():
            if (target/name).read_bytes()!=value.encode():raise ValueError('Burst export changed: '+name)
    else:
        target.mkdir(parents=True,exist_ok=True)
        for name,value in outputs.items():(target/name).write_text(value)
    inv=json.loads(outputs['inventory.json']);print(json.dumps({k:inv[k] for k in ('dataset_state','closed_timing_units','periods','bursts')}))


if __name__=='__main__':main()
