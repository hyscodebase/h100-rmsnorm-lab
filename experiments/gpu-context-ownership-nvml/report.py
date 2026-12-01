"""Offline local-byte audit of the single context-lifecycle diagnostic.

No Git, SSH, subprocess, NVML client construction or GPU execution. Publication
authentication and native execution are separate from this preserved-byte audit.
"""
import argparse
import base64
import csv
import io
from pathlib import Path
import re
import tarfile

import protocol as k

ROOT=Path(__file__).resolve().parents[2]
RESULT=Path('results/gpu-context-ownership-nvml')
MAX_FILE=64*(1<<20)
MAX_ARCHIVE=128*(1<<20)


def require(value,message):
    if not value:raise ValueError(message)


class Reader:
    def __init__(self,root):self.root=Path(root).resolve();self.inventory={}
    def read(self,name):
        name=Path(name);require(not name.is_absolute() and '..' not in name.parts,'Unsafe evidence path')
        p=self.root/name
        for part in (p,*p.parents):
            if part==self.root:break
            require(not part.is_symlink(),'Symlink evidence is unsupported')
        require(p.is_file() and p.stat().st_size<=MAX_ARCHIVE,'Missing or oversized evidence: '+str(name))
        data=p.read_bytes();self.inventory[name.as_posix()]=k.sha(data);return data
    def json(self,name):return k.strict_json(self.read(name))


def source_inputs(reader,result):
    plan_path=Path('experiments/gpu-context-ownership-nvml/plan.json');raw=reader.read(plan_path)
    plan=k.strict_json(raw);k.require_registered(plan)
    pin_raw=reader.read(result/'SOURCE_PIN.json');pin=k.strict_json(pin_raw)
    require(pin.get('schema_version')==1 and pin.get('study_id')==k.STUDY_ID
        and pin.get('plan_sha256')==k.sha(raw),'Source pin study/plan differs')
    k._hex(pin.get('source_revision'),40,'source revision')
    require(set(pin.get('controller',{}))==set(k.CONTROL_NAMES),'Controller set differs')
    for name,digest in pin['controller'].items():require(k.sha(reader.read(name))==digest,'Source changed: '+name)
    require(pin.get('dependencies')=={k.PARENT_ENERGY_COUNTER_PATH:k.PARENT_ENERGY_COUNTER_SHA256},'Dependency set differs')
    for name,digest in pin['dependencies'].items():require(k.sha(reader.read(name))==digest,'Dependency changed')
    reg=plan['registration']
    for prefix in ['prior_energy','prior_pilot','prior_context','prior_v2']:
        data=reader.read(reg[prefix+'_record_path']);require(k.sha(data)==reg[prefix+'_record_sha256'],'Predecessor bytes differ')
    for name in ['report.py','test_report.py']:
        path=Path('experiments/gpu-context-ownership-nvml')/name
        if (reader.root/path).exists():reader.read(path)
    proof=dict(plan_sha256=k.sha(raw),source_pin_sha256=k.sha(pin_raw),source_revision=pin['source_revision'],
        prior_v2_record_sha256=reg['prior_v2_record_sha256'],prior_context_record_sha256=reg['prior_context_record_sha256'],prior_energy_record_sha256=reg['prior_energy_record_sha256'],prior_pilot_record_sha256=reg['prior_pilot_record_sha256'],
        required_gpu_uuid=k.GPU_UUID,required_gpu_driver=k.GPU_DRIVER)
    return plan,proof


def unpack(data):
    require(len(data)<=MAX_ARCHIVE,'Archive too large');files={};total=0
    with tarfile.open(fileobj=io.BytesIO(data),mode='r:gz') as archive:
        members=archive.getmembers();require(len(members)<=128,'Too many archive members')
        for member in members:
            p=Path(member.name)
            require(member.isfile() and not p.is_absolute() and '..' not in p.parts
                and member.name not in files and 0<=member.size<=MAX_FILE,'Unsafe archive member')
            total+=member.size;require(total<=MAX_ARCHIVE,'Archive expansion too large')
            files[member.name]=archive.extractfile(member).read()
    return files


def transport_inputs(reader,result,record_raw,proof):
    base=result/'transport';archive=base/'ssh.stdout.tar.gz'
    require((reader.root/archive).is_file(),'Closed record requires its original transport archive')
    files=unpack(reader.read(archive));require(files.get('record.json')==record_raw,'Archive/canonical record differs')
    metadata=k.strict_json(files.get('transport.json',b'null'))
    require(isinstance(metadata,dict) and metadata.get('source_pin_sha256')==proof['source_pin_sha256'],
        'Transport source pin binding differs')
    request=reader.json(base/'request.json');ssh=reader.json(base/'ssh.json');reader.read(base/'ssh.stderr')
    require(request.get('source_pin_sha256')==proof['source_pin_sha256']
        and request.get('source_revision')==proof['source_revision'],'Original request source differs')
    require(ssh.get('returncode')==0 and ssh.get('timed_out') is False,'Original SSH transport did not close')
    record=k.strict_json(record_raw)
    require(type(metadata.get('cli_returncode')) is int
        and metadata['cli_returncode']==record.get('supervisor_returncode'),'Transport/CLI closure differs')
    for name,data in files.items():
        if name=='record.json':continue
        target=result/'artifacts'/name.removeprefix('artifacts/') if name.startswith('artifacts/') else base/'downloaded'/name
        require(reader.read(target)==data,'Extracted transport bytes differ: '+name)
    return files


def evidence_rows(record,reader,result):
    contexts=[];points={};known_fills=0;logical_bytes=0
    def add(samples,stage):
        for s in samples:
            if s.get('status')=='valid':k._check_sample(s,context=stage)
            key=(s.get('query_start_ns'),s.get('query_end_ns'))
            if key not in points:points[key]=dict(stage_references=[],**s)
            points[key]['stage_references'].append(stage)
    add(record.get('before_empty_samples',[]),'initial_empty')
    for c in record.get('contexts',[]):
        i=c.get('index');ready=c.get('ready',{});done=c.get('child_done',{})
        finished=(done.get('device_sync') is True and done.get('fill_nodes')==4096
            and done.get('graph_replays')==64 and done.get('allocation_bytes')==c.get('allocation_bytes'))
        if finished:
            known_fills+=4096;logical_bytes+=c['allocation_bytes']*4096
        owner=None
        for sample in c.get('pre_samples',[]):
            if sample.get('status')=='valid':
                k._check_sample(sample,context='context%s/pre_samples'%i)
                processes=sample.get('processes',[])
                if len(processes)==1:
                    owner={name:processes[0][name] for name in ('pid','process_name')}
                    break
        if c.get('reported_owner') is not None:
            require(c['reported_owner']==owner,'Context owner annotation differs from original process evidence')
        contexts.append(dict(index=i,allocation_bytes=c.get('allocation_bytes'),nonce=c.get('nonce'),
            child_pid=c.get('spawn_pid'),reported_owner=owner,process_name_available=bool(owner and owner['process_name']),known_fixed_work_completed=finished,
            work_start_ns=done.get('work_start_ns'),work_end_ns=done.get('work_end_ns'),canary_valid=done.get('canary_valid'),
            initialization=ready.get('initialization'),exit=c.get('exit'),memory_restored=c.get('memory_restored')))
        for stage in ['before_empty_samples','pre_samples','during_poll_samples','during_samples','post_samples','after_empty_samples','exit_inventory_polls']:
            add(c.get(stage,[]),'context%s/%s'%(i,stage))
        for kind,item in ready.get('fill_codegen',{}).get('artifacts',{}).items():
            data=base64.b64decode(item['base64'],validate=True)
            require(k.sha(data)==item.get('sha256') and len(data)==item.get('size_bytes'),'Compiled artifact metadata differs')
    for name,descriptor in record.get('artifacts',{}).items():
        require(re.fullmatch(r'context[012]-fill-[a-f0-9]{64}\.(ptx|cubin|ttgir)',name),'Unsafe artifact filename')
        data=reader.read(result/'artifacts'/name)
        require(k.sha(data)==descriptor.get('sha256') and len(data)==descriptor.get('size_bytes'),'Retained compiled artifact differs')
    return contexts,list(points.values()),known_fills,logical_bytes


def csv_bytes(rows):
    if not rows:return b''
    fields=list(dict.fromkeys(key for row in rows for key in row));stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n');writer.writeheader()
    writer.writerows({key:k.canonical(value).decode() if isinstance(value,(dict,list)) else value for key,value in row.items()} for row in rows)
    return stream.getvalue().encode()


def build(root=ROOT,result=RESULT):
    reader=Reader(root);result=Path(result);plan,proof=source_inputs(reader,result)
    for directory in ('preflight','post-closure','monitoring'):
        base=reader.root/result/directory
        if base.exists():
            for path in sorted(base.rglob('*')):
                if path.is_file():reader.read(path.relative_to(reader.root))
    record_path=result/'record.json';record=None;validation=None;rows=[];points=[];fills=logical=0
    if (reader.root/record_path).exists():
        raw=reader.read(record_path);record=k.strict_json(raw)
        require(record.get('public_proof')==proof,'Record/source public proof differs')
        transport_inputs(reader,result,raw,proof)
        try:validation=k.validate_completed_record(plan,record)
        except (ValueError,KeyError,TypeError) as exc:
            if record.get('status')=='qualified':raise
            validation=dict(status='review_required',qualified=False,validation_error=str(exc))
        rows,points,fills,logical=evidence_rows(record,reader,result)
    state='pending' if record is None else validation['status']
    summary=dict(schema_version=1,study_id=k.STUDY_ID,dataset_state=state,registered=True,
        validation=validation,public_proof=proof,contexts_observed=len(rows),registered_contexts=3,
        known_completed_graph_fill_nodes=fills,known_logical_fill_bytes=logical,unique_resource_queries=len(points),
        work_scope='Known completed fixed replay windows only; initialization/capture/partial work separately retained. Logical writes are not physical DRAM counters.',
        interpretation='Behavioral context-lifecycle association on one device/driver only; no general PID translation, continuous exclusivity, performance or energy claim.',
        inputs_sha256=dict(sorted(reader.inventory.items())))
    prose='# Controlled CUDA-context lifecycle qualification\n\nState: **'+state+'**. Observed contexts: '+str(len(rows))+'/3.\n\n'
    prose+='This audit compares preserved source/pin/record/transport/artifact bytes locally. It does not fetch publication Git objects, execute subprocesses, construct NVML clients or replay GPU work.\n\n'
    prose+='A passing result requires all three controlled creation/allocation/work/teardown trials, raw native-buffer singleton process observations, actual graph/binary/canary evidence and complete child cleanup. It supports behavioral coupling of a device process row to these controlled contexts. It does not establish generic PID namespace equivalence or attribution under arbitrary co-tenancy. Resource observations are points, and selected canaries are not full-buffer hashes.\n\n'
    for row in rows:prose+='- Context '+str(row['index'])+': allocation '+str(row['allocation_bytes'])+' bytes; known fixed work completed='+str(row['known_fixed_work_completed'])+'; restored='+str(row['memory_restored'])+'.\n'
    outputs={'summary.json':k.canonical(summary)+b'\n','REPORT.md':prose.encode(),'contexts.csv':csv_bytes(rows),'resources.csv':csv_bytes(points)}
    inventory=dict(reader.inventory)
    for name,data in outputs.items():inventory[(result/name).as_posix()]=k.sha(data)
    outputs['SHA256SUMS']=''.join(h+'  '+name+'\n' for name,h in sorted(inventory.items())).encode()
    return summary,outputs


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--check-only',action='store_true');p.add_argument('--verify',action='store_true');args=p.parse_args(argv)
    try:
        summary,outputs=build()
        if args.verify:
            require(all((ROOT/RESULT/name).read_bytes()==data for name,data in outputs.items()),'Frozen exports differ')
        elif not args.check_only:
            for name,data in outputs.items():(ROOT/RESULT/name).write_bytes(data)
        print(k.canonical(dict(state=summary['dataset_state'],contexts=summary['contexts_observed'],check_only=args.check_only,verify=args.verify)).decode());return 0
    except (ValueError,KeyError,TypeError,OSError) as exc:
        print(type(exc).__name__+': '+str(exc),file=__import__('sys').stderr);return 1


if __name__=='__main__':raise SystemExit(main())
