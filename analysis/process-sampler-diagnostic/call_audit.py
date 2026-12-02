"""Post-hoc host wrapper envelopes; never changes frozen coverage or timing."""
import csv,hashlib,io,json,math,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/process-sampler-diagnostic'
sys.path.insert(0,str(ROOT/'experiments/process-sampler-diagnostic'));import report
import stream_contract as framing
sha=lambda raw:hashlib.sha256(raw).hexdigest()


def audit_events(raw):
    if not isinstance(raw,bytes) or len(raw)>framing.MAX_BYTES:raise ValueError('Bounded call-log bytes required')
    lines=raw.splitlines(keepends=True);tail=b''
    if lines and not lines[-1].endswith(b'\n'):tail=lines.pop()
    if len(lines)>8192:raise ValueError('Call event count bound exceeded')
    pending=None;envelopes=[];anomalies=[]
    for index,line in enumerate(lines):
        if len(line)>framing.MAX_LINE:raise ValueError('Call event line too long')
        row=framing.strict_json(line);phase=row.get('phase');start=row.get('start_monotonic_seconds');function=row.get('function')
        if not isinstance(function,str) or not function.startswith('nvml') or type(start) not in (int,float) or not math.isfinite(start):raise ValueError('Invalid host call identity/clock')
        if phase=='start':
            if pending is not None:anomalies.append(dict(event=index,reason='new_start_before_previous_end',pending=pending))
            pending=dict(function=function,start_monotonic_seconds=start)
        elif phase=='end':
            end=row.get('end_monotonic_seconds')
            if type(end) not in (int,float) or not math.isfinite(end) or end<start:raise ValueError('Invalid host call end')
            if pending is None or (pending['function'],pending['start_monotonic_seconds'])!=(function,start):anomalies.append(dict(event=index,reason='end_without_matching_start'))
            envelopes.append(dict(function=function,start_monotonic_seconds=start,end_monotonic_seconds=end,host_envelope_seconds=end-start,status=row.get('status'),error=row.get('error')));pending=None
        else:raise ValueError('Unknown call event phase')
    return dict(envelopes=envelopes,unfinished_call=pending,trailing_bytes_hex=tail.hex(),anomalies=anomalies,event_count=len(lines),scope='Python/log-write/scheduling/native-call host wrappers, not isolated NVML latency or a cause')


def csv_bytes(rows):
    if not rows:return b''
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows);return stream.getvalue().encode()


def build():
    summary,exports=report.build(root=ROOT)
    for name,raw in exports.items():
        if (BASE/name).read_bytes()!=raw:raise ValueError('Scientific exports changed: '+name)
    rows,logs=[],[];inputs={}
    for name,digest in summary['inputs_sha256'].items():
        if not name.startswith('results/process-sampler-diagnostic/transport/') or '/downloaded/record-artifacts/' not in name or not name.endswith(('snapshot-calls.jsonl','-calls.jsonl')):continue
        path=ROOT/name;raw=path.read_bytes()
        if sha(raw)!=digest:raise ValueError('Retained call bytes changed')
        # Use immutable thread snapshot only; the original thread log duplicates it.
        if '-snapshot-calls.jsonl' not in name and '/sampler-' in name and '-A-' in path.name:continue
        parsed=audit_events(raw);inputs[name]=digest
        for event in parsed['envelopes']:rows.append(dict(file=name,**event))
        logs.append(dict(file=name,event_count=parsed['event_count'],complete_envelopes=len(parsed['envelopes']),unfinished_call=parsed['unfinished_call'],trailing_bytes_hex=parsed['trailing_bytes_hex'],anomalies=parsed['anomalies']))
    inventory=dict(scope='Post-hoc host-call provenance only; no timing exclusion, eligibility change, isolated GIL/NVML/driver cause, CPU saving or energy estimate. Pilot and timing paths remain explicit; startup/shutdown are not loaded GPU intervals.',dataset_state=summary['dataset_state'],successful_timing_units=summary['successful_timing_units'],log_files=len(logs),complete_envelopes=len(rows),logs=logs,input_sha256=inputs,script_sha256=sha(Path(__file__).read_bytes()))
    return {'inventory.json':json.dumps(inventory,indent=2,sort_keys=True).encode()+b'\n','envelopes.csv':csv_bytes(rows),'README.md':('# Host-call wrapper envelopes\n\n'+inventory['scope']+'\n').encode()}

if __name__=='__main__':
    outputs=build();destination=BASE/'call-audit';destination.mkdir(exist_ok=True)
    for name,raw in outputs.items():(destination/name).write_bytes(raw)
    d=json.loads(outputs['inventory.json']);print(json.dumps({key:d[key] for key in ('dataset_state','successful_timing_units','log_files','complete_envelopes')}))
