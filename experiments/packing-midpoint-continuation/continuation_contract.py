"""Administrative continuation gates; CPU bytes only, no native/GPU calls."""
import hashlib,json,re,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'experiments/packing-midpoint'))
import campaign as c
k=c.k
NS='experiments/packing-midpoint-continuation'
BASE='results/packing-midpoint-continuation'
CONTROLS=tuple(NS+'/'+name for name in ('PLAN.md','plan.json','reviewed-config.json','continuation_contract.py','coordinator.py','report.py','test_continuation.py'))
sha=lambda data:hashlib.sha256(data).hexdigest()

def require(ok,message):
    if not ok:raise ValueError(message)

def read(root,name):
    root=Path(root).resolve();relative=Path(name)
    require(not relative.is_absolute() and '..' not in relative.parts,'Unsafe continuation path')
    path=root/relative
    require(path.resolve().is_relative_to(root),'Evidence escaped root')
    for p in (path,*path.parents):
        if p==root:break
        require(not p.is_symlink(),'Symlink continuation evidence')
    require(path.is_file() and path.stat().st_size<=c.MAX_ARCHIVE,'Missing/oversized continuation evidence')
    return path.read_bytes()

def check(spec,root=ROOT,*,reader=None,registered=True):
    get=reader or (lambda name:read(root,name));plan=json.loads(get('experiments/packing-midpoint/plan.json'));k.require_registered(plan)
    require(spec.get('schema_version')==1 and (not registered or spec.get('registered') is True),'Unregistered continuation')
    all_jobs=c.jobs(plan,'timing')
    require(spec.get('parent_study_id')==plan['study_id'] and spec.get('continuation_id')=='midpoint-user-stop-continuation-20261202','Wrong parent/episode')
    require(spec.get('original_closed_jobs')==[list(j) for j in all_jobs[:11]]
        and spec.get('remaining_jobs')==[list(j) for j in all_jobs[11:]],'Continuation must retain original prefix and exact remaining order')
    for flag in ('no_original_runtime_changes','retain_cancelled_periods_as_unadmitted','discard_no_bursts_in_completed_units'):
        require(spec.get(flag) is True,'Continuation changed preservation rule: '+flag)
    require(spec.get('allow_retry_of_new_failures') is False,'Automatic retries prohibited')
    baseline_raw=get(BASE+'/BASELINE_SUMMARY.json');baseline=json.loads(baseline_raw)
    require(sha(baseline_raw)==spec.get('baseline_summary_sha256') and baseline.get('successful_timing_units')==11
        and baseline.get('observed_admitted_periods')==88 and baseline.get('registered') is True,'Baseline snapshot differs')
    source=baseline['source']
    require(source['qualification_revision']==spec.get('source_revision')=='80b14a0a244599e67aef76ce7b9e55c7c7c9fdcf'
        and source['pipeline_pin_sha256']==spec.get('pipeline_pin_sha256')=='9dc2d2cc3092ae8c9ff2a11fd0a806a79a808ad8a932f23e747fd3079ecceadf','Original frozen source differs')
    for name,digest in baseline['inputs_sha256'].items():require(sha(get(name))==digest,'Baseline input changed: '+name)
    require(sha(get('results/packing-midpoint/TIMING_PIN.json'))==spec.get('timing_pin_sha256')=='410caa12595545536606d18a53c0a623d4600cec9d5824c0e3855d02cb10537a','Original timing work changed')
    inventory=spec.get('cancelled_inventory',{});require(bool(inventory),'Missing cancellation inventory')
    for name,digest in inventory.items():
        require(name.startswith(BASE+'/cancelled-original/') and sha(get(name))==digest,'Cancellation evidence changed')
    prefix=BASE+'/cancelled-original/'
    for name in ('receipt.json','request.json','ssh.json','ssh.stdout.tar.gz','ssh.stderr','STOP_REQUEST.json','downloaded/record.json'):
        require(prefix+name in inventory,'Missing required cancellation evidence: '+name)
    files=c.unpack(get(prefix+'ssh.stdout.tar.gz'))
    for name,data in files.items():require(get(prefix+'downloaded/'+name)==data,'Cancelled extracted bytes changed')
    record=json.loads(files['record.json']);transport=json.loads(files['transport.json']);receipt=json.loads(get(prefix+'receipt.json'))
    require(sha(files['record.json'])==spec.get('cancelled_record_sha256') and spec.get('cancelled_job')==['timing',64,8004]
        and (record.get('mode'),record.get('pool'),record.get('seed'))==('timing',64,8004)
        and record.get('status')=='unit_interrupted' and record.get('supervisor_signal')=='SIGTERM'
        and record.get('supervisor_closed') is True and record.get('supervisor_returncode')==143
        and transport.get('cli_returncode')==143 and transport.get('timed_out') is False
        and record.get('gate_passed') is False and receipt.get('phase')=='aborted','Original failure is not a closed user cancellation')
    stop=json.loads(get(prefix+'STOP_REQUEST.json'));observed=json.loads(stop['stdout'])
    require(stop.get('returncode')==0 and observed.get('supervisor_absent') is True and observed.get('closed') is True
        and observed.get('status')=='unit_interrupted' and observed.get('signal')=='SIGTERM','User-stop closure not confirmed')
    require(spec.get('output_dir')=='/root/Data/h100-vllm034-cu126/qualification/paired-midpoint-four-two-packing-20261201-continuation-20261202','Unique continuation output required')
    require(record['public_proof']['pipeline_pin_sha256']==spec['pipeline_pin_sha256'],'Cancelled source differs')
    return spec

def load(root=ROOT,*,registered=True):
    return check(json.loads(read(root,NS+'/plan.json')),root,registered=registered)

def compare_configs(original,new,spec):
    old=json.loads(json.dumps(original));new=json.loads(json.dumps(new))
    require(new['remote']['output_dir']==spec['output_dir'] and new['remote']['output_dir']!=old['remote']['output_dir'],'Reused remote output prohibited')
    for name in ('state_dir','results_dir'):
        require(new['local'][name]!=old['local'][name],'Reused local stage prohibited')
        new['local'][name]=old['local'][name]
    new['remote']['output_dir']=old['remote']['output_dir']
    require(old==new,'Only output/state paths may change; all scientific inputs and environment fixed')

def source_pin(root=ROOT,*,publication=True):
    pin=json.loads(read(root,BASE+'/CONTINUATION_PIN.json'))
    require(re.fullmatch('[a-f0-9]{40}',str(pin.get('revision'))) and set(pin.get('controller',{}))==set(CONTROLS),'Complete continuation source pin required')
    for name,digest in pin['controller'].items():
        raw=read(root,name);require(sha(raw)==digest,'Continuation source changed: '+name)
        if publication:require(c.git(root,'cat-file','blob',pin['revision']+':'+name)==raw,'Continuation literal publication differs')
    return pin

def prepare_binding(plan,config_path,stage):
    spec=load();source_pin();require(stage=='timing','No continuation recalibration')
    require(c.git(ROOT,'cat-file','blob',spec['baseline_publication_revision']+':results/packing-midpoint/summary.json')==read(ROOT,BASE+'/BASELINE_SUMMARY.json'),'Original literal baseline publication differs')
    config,binding,evidence=c.prepare_binding(plan,config_path,stage)
    original=json.loads(read(ROOT,'results/packing-midpoint/transport/timing/campaign-config.json'))
    compare_configs(original,config,spec)
    require(binding['qualification_revision']==spec['source_revision'] and binding['timing']['sha256']==spec['timing_pin_sha256'],'Prepared original source/work differs')
    return config,binding,evidence
