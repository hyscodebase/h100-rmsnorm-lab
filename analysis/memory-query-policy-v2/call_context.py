"""Match raw call logs to trace frames and retain explicit measurement context."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import call_audit
import diagnostic

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/memory-query-policy-v2'
sha=lambda raw:hashlib.sha256(raw).hexdigest()
KEYS=('function','start_monotonic_seconds','end_monotonic_seconds','status','error')


def key(envelope):
    return tuple(envelope.get(name) for name in KEYS)


def match_context(raw, telemetry):
    """Require exact sample/READY envelopes, retaining all unreferenced calls."""
    parsed=call_audit.audit_events(raw)
    available=Counter(key(e) for e in parsed['envelopes'])
    contexts=defaultdict(list)
    ready=telemetry['lifecycle_receipt']['stream']['ready']
    for envelope in ready['initialization_trace']:
        contexts[key(envelope)].append('initialization_before_ready')
    for scope,samples in (('sample_start_inside_period',telemetry['samples']),
                          ('sample_start_outside_period',telemetry['out_of_window_samples'])):
        for sample in samples:
            for envelope in sample.get('function_envelopes',[]):
                contexts[key(envelope)].append(scope)
    if any(available[k]!=len(scopes) for k,scopes in contexts.items()):
        raise ValueError('Trace/READY function envelopes differ from raw call log')
    rows=[]
    for envelope in parsed['envelopes']:
        scopes=contexts.get(key(envelope))
        scope=scopes.pop() if scopes else 'unreferenced_call_including_shutdown'
        rows.append(dict(context=scope,**envelope))
    return rows,dict(unfinished_call=parsed['unfinished_call'],trailing_bytes_hex=parsed['trailing_bytes_hex'],
                    anomalies=parsed['anomalies'],unreferenced_calls=sum(r['context']=='unreferenced_call_including_shutdown' for r in rows))


def build():
    summary,records=diagnostic.verified_snapshot()
    attempts={(r['seed'],r['pool']):r['attempt'] for r in summary['stages']['timing']['attempts'] if r['admitted']}
    rows,logs=[],[]
    inputs={}
    for record in records:
        attempt=attempts[record['seed'],record['pool']]
        for period in record['periods']:
            telemetry=period['telemetry']
            descriptor=telemetry['raw_files']['calls.jsonl']
            path=BASE/'transport/timing/attempts'/attempt/'downloaded/record-artifacts'/descriptor['artifact']
            name=path.relative_to(ROOT).as_posix();raw=path.read_bytes();digest=sha(raw)
            if digest!=descriptor['sha256'] or summary['inputs_sha256'].get(name)!=digest:
                raise ValueError('Scientific inventory does not authenticate raw call log')
            inputs[name]=digest
            matched,retained=match_context(raw,telemetry)
            identity=dict(seed=record['seed'],pool=record['pool'],period=period['index'],backend=period['backend'],method=telemetry['method'],profile=telemetry['profile'])
            for envelope in matched:
                rows.append(dict(**identity,**envelope,
                    call_start_inside_period=period['period_start_monotonic_seconds']<=envelope['start_monotonic_seconds']<=period['period_end_monotonic_seconds'],
                    call_end_after_period=envelope['end_monotonic_seconds']>period['period_end_monotonic_seconds']))
            logs.append(dict(**identity,file=name,**retained))
    groups=[]
    population=defaultdict(list)
    for row in rows:population[row['profile'],row['context'],row['function']].append(row)
    for (profile,context,function),selected in sorted(population.items()):
        groups.append(dict(method='independent_process',profile=profile,context=context,function=function,envelopes=diagnostic.stats(r['host_envelope_seconds'] for r in selected),
            envelopes_over_1_5_seconds=sum(r['host_envelope_seconds']>1.5 for r in selected),
            nonzero_status_count=sum(r['status'] not in (0,None) for r in selected),error_count=sum(r['error'] is not None for r in selected)))
    inventory=dict(dataset_state=summary['dataset_state'],successful_timing_units=len(records),
        periods=len(logs),complete_envelopes=len(rows),groups=groups,logs=logs,
        scope='Post-hoc exact correspondence of raw call logs with READY and inside/outside sample trace envelopes. All other complete/unfinished/trailing/anomalous call bytes remain represented. Startup/shutdown are separate from measured samples. Host wrappers include log writes, Python, scheduling and native calls; no pure API latency, GIL/driver cause or new eligibility criterion.',
        threshold_scope='The 1.5s wrapper count is descriptive only; the frozen criterion applies to sample-start gaps, not individual function envelopes.',
        input_sha256=inputs,summary_sha256=sha((BASE/'summary.json').read_bytes()),script_sha256=sha(Path(__file__).read_bytes()),
        parser_sha256=sha(Path(call_audit.__file__).read_bytes()))
    text='# Call/trace correspondence and measurement context\n\n'+inventory['scope']+'\n\n'+inventory['threshold_scope']+'\n\n'
    text+='| Profile | Function | Measured-sample call envelopes | Median / maximum wrapper (s) | Wrappers >1.5s |\n| --- | --- | ---: | ---: | ---: |\n'
    for g in groups:
        if g['context']!='sample_start_inside_period':continue
        d=g['envelopes'];text+=f"| {g['profile']} | {g['function']} | {d['n']} | {d['median']:.6g} / {d['maximum']:.6g} | {g['envelopes_over_1_5_seconds']} |\n"
    text+='\nFull initialization, outside-window and unreferenced/shutdown groups are preserved in inventory.json and envelopes.csv. A sample may start inside a period while a later function starts or ends outside it; both flags remain in the CSV. No observations are removed from the scientific report.\n'
    outputs={'inventory.json':json.dumps(inventory,indent=2,sort_keys=True).encode()+b'\n',
             'envelopes.csv':diagnostic.csv_bytes(rows),'README.md':text.encode()}
    outputs['SHA256SUMS']=''.join(sha(raw)+'  '+name+'\n' for name,raw in sorted(outputs.items())).encode()
    return outputs


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    outputs=build();destination=BASE/'call-context'
    if args.verify:
        for name,raw in outputs.items():
            if (destination/name).read_bytes()!=raw:raise ValueError('Call-context export differs: '+name)
    else:
        destination.mkdir(exist_ok=True)
        for name,raw in outputs.items():(destination/name).write_bytes(raw)
    inventory=json.loads(outputs['inventory.json']);print(json.dumps({k:inventory[k] for k in ('dataset_state','successful_timing_units','periods','complete_envelopes')}))


if __name__=='__main__':main()
