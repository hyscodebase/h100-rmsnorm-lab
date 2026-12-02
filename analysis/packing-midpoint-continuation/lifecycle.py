"""Two-date resumed cohort lifecycle-clock inventory. No claim of whole-session GPU activity."""
import csv
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
NAMESPACE='packing-midpoint-continuation'
result=ROOT/'results'/NAMESPACE
sha=lambda b:hashlib.sha256(b).hexdigest()
snapshot=json.loads((result/'summary.json').read_bytes())
if snapshot['dataset_state']!='complete' or snapshot['successful_timing_units']!=18:raise ValueError('Lifecycle final inventory requires18closed units')
inputs={};rows=[]
def read(path):
    data=path.read_bytes();inputs[path.relative_to(ROOT).as_posix()]=sha(data);return data
for name in sorted(snapshot['inputs_sha256']):
    if not name.startswith(('results/packing-midpoint/transport/timing/attempts/','results/packing-midpoint-continuation/transport/timing/attempts/')) or not name.endswith('/receipt.json'):continue
    path=ROOT/name
    receipt=json.loads(read(path))
    if receipt['phase']!='accepted':continue
    folder=path.parent;raw=read(folder/'downloaded/record.json');record=json.loads(raw)
    assert sha(raw)==receipt['files_sha256']['record.json']
    envelope_raw=read(folder/'downloaded/transport.json');envelope=json.loads(envelope_raw)
    assert sha(envelope_raw)==receipt['files_sha256']['transport.json']
    assert record['supervisor_closed'] is True and record['status']=='measured'
    t={n:datetime.fromisoformat(record[n]).timestamp() for n in ('started_utc','finished_utc','supervisor_closed_utc')}
    assert envelope['started_unix']<=t['started_utc']<=t['finished_utc']<=t['supervisor_closed_utc']<=envelope['finished_unix']
    rows.append(dict(episode='continuation_20261202' if NAMESPACE in path.parts else 'original_20261201',seed=record['seed'],pool=record['pool'],attempt=receipt['attempt'],
        remote_envelope_start_unix=envelope['started_unix'],worker_record_start_unix=t['started_utc'],
        worker_record_finish_unix=t['finished_utc'],supervisor_closed_unix=t['supervisor_closed_utc'],
        remote_envelope_finish_unix=envelope['finished_unix'],local_receipt_finished_utc=receipt['finished_utc'],
        original_ssh_recovered='original_transport_error' in receipt,
        envelope_seconds=envelope['finished_unix']-envelope['started_unix'],
        recorded_worker_seconds=t['finished_utc']-t['started_utc'],
        period_wall_seconds=sum(p['wall_seconds'] for p in record['periods']),
        cuda_event_seconds=sum(p['cuda_event_seconds'] for p in record['periods'])))
rows.sort(key=lambda row:row['remote_envelope_start_unix'])
for index,row in enumerate(rows):
    row['gap_from_previous_closed_seconds']=None if not index else row['remote_envelope_start_unix']-rows[index-1]['supervisor_closed_unix']
    assert row['gap_from_previous_closed_seconds'] is None or row['gap_from_previous_closed_seconds']>=0
out=result/'lifecycle-audit';out.mkdir(exist_ok=True)
buf=io.StringIO(newline='');writer=csv.DictWriter(buf,fieldnames=list(rows[0]) if rows else ['seed'],lineterminator='\n');writer.writeheader();writer.writerows(rows)
(out/'units.csv').write_text(buf.getvalue())
summary=dict(scope='Post-hoc host lifecycle and measured-clock inventory; all source intervals are retained separately. Remote wrapper envelopes include CPU gates, capture/validation/cleanup and post-source checks; later archive transfer is outside those envelopes; they are not GPU-active time. CUDA-event seconds sum measured intervals only. Gaps between registered unit lifecycles are not sampled utilization and are not labeled device-idle time.',namespace=NAMESPACE,closed_units=len(rows),first_envelope_start_unix=rows[0]['remote_envelope_start_unix'] if rows else None,last_supervisor_closed_unix=rows[-1]['supervisor_closed_unix'] if rows else None,total_cuda_event_seconds=sum(r['cuda_event_seconds'] for r in rows),total_period_wall_seconds=sum(r['period_wall_seconds'] for r in rows),sum_remote_envelope_seconds=sum(r['envelope_seconds'] for r in rows),max_gap_between_closed_and_next_envelope_seconds=max((r['gap_from_previous_closed_seconds'] or 0 for r in rows),default=0),input_sha256=inputs,script_sha256=sha(Path(__file__).read_bytes()))
(out/'inventory.json').write_text(json.dumps(summary,indent=2)+'\n')
(out/'README.md').write_text('# Collection lifecycle clocks\n\n'+summary['scope']+'\n\nClosed units: '+str(len(rows))+'. Measured CUDA-event total: '+format(summary['total_cuda_event_seconds']/60,'.3f')+' minutes. The largest interval from a previous supervisor closure to the next remote unit start is '+format(summary['max_gap_between_closed_and_next_envelope_seconds'],'.3f')+' seconds. Each unit and clock appears in units.csv; inventory.json binds all original receipt/record/envelope bytes. These descriptive fields do not change the scientific performance or telemetry decisions.\n')
print(json.dumps({k:v for k,v in summary.items() if k!='input_sha256'}))
