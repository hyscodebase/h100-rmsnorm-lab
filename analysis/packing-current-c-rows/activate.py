"""Explicit local registration/pinning; never contacts native/GPU host."""
import argparse,copy,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];NS='experiments/packing-current-c-rows';BASE=ROOT/'results/packing-current-c-rows'
sys.path.insert(0,str(ROOT/NS));import protocol as k
import campaign as c

def register(revision):
    if not re.fullmatch('[a-f0-9]{40}',revision):raise ValueError('Literal completed preceding publication required')
    dp=ROOT/NS/'design.json';pp=k.PLAN_PATH;before={dp:dp.read_bytes(),pp:pp.read_bytes()}
    design=json.loads(before[dp]);plan=json.loads(before[pp])
    if design['registered'] or plan['registered']:raise ValueError('Preserve already registered source')
    active=design['registration']['preceding_active_study'];raw=(ROOT/active['path']).read_bytes();s=json.loads(raw)
    if s.get('dataset_state')!='complete' or s.get('successful_timing_units')!=18 or s.get('observed_admitted_periods')!=144:raise ValueError('Preceding GPU cohort not fully closed')
    if c.git(ROOT,'cat-file','blob',revision+':'+active['path'])!=raw:raise ValueError('Preceding bytes differ from literal publication')
    active.update(sha256=k.sha(raw),publication_revision=revision);design['registered']=True;plan['registered']=True;plan['row_factorial']=design
    try:
        dp.write_text(json.dumps(design,indent=2,ensure_ascii=False)+'\n');pp.write_text(json.dumps(plan,indent=2)+'\n')
        k.require_registered(k.load_plan());k.verify_positive_prerequisite(k.load_plan())
    except BaseException:
        for p,raw in before.items():p.write_bytes(raw)
        raise
    print(json.dumps(dict(status='pass',stage='local_registration',preceding_publication=revision,gpu_executed=False)))

def pin(revision):
    plan=k.load_plan();k.require_registered(plan)
    if not re.fullmatch('[a-f0-9]{40}',revision):raise ValueError('Literal source revision required')
    k.verify_positive_prerequisite(plan);controls={}
    for name in k.CONTROL_NAMES:
        raw=(ROOT/name).read_bytes()
        if c.git(ROOT,'cat-file','blob',revision+':'+name)!=raw:raise ValueError('Source control differs from publication: '+name)
        controls[name]=k.sha(raw)
    value=dict(schema_version=1,study_id=k.STUDY_ID,qualification_revision=revision,plan_sha256=k.sha(k.PLAN_PATH.read_bytes()),prior_ablation_summary_sha256=plan['registration']['prior_ablation_summary_sha256'],controller=controls)
    BASE.mkdir(parents=True,exist_ok=True);path=BASE/'PIPELINE_PIN.json';raw=(json.dumps(value,indent=2)+'\n').encode()
    if path.exists() and path.read_bytes()!=raw:raise ValueError('Preserve different existing source pin')
    path.write_bytes(raw);k._pipeline_pin(ROOT,path,plan)
    old=json.loads((ROOT/'results/four-physical-c-buffer-pipeline/transport/pilot/campaign-config.json').read_bytes());prior=ROOT/'results/current-four-physical-qualification'
    local={name:str(prior/file) for name,file in dict(source_pin='SOURCE_PIN.json',build_manifest='BUILD_MANIFEST.json',ablation_summary='summary.json',matched_audit='MATCHED_PREDECESSOR.json',source_identity='SOURCE_IDENTITY.json').items()}
    local.update(pipeline_pin=str(path),timing_pin=None,pilot_record=None,state_dir=str(ROOT/'.lab/packing-current-c-rows/coordinator'),results_dir=str(ROOT/'.lab/packing-current-c-rows/collected'))
    remote=old['remote'];remote.update(pipeline_pin='/root/Data/h100-vllm034-cu126/qualification-inputs/paired-current-c-rows-20261202/PIPELINE_PIN.json',timing_pin=None,output_dir='/root/Data/h100-vllm034-cu126/qualification/paired-512-2048-four-current-c-20261202')
    config=dict(schema_version=1,reviewed=True,review_url='https://github.com/hyscodebase/h100-rmsnorm-lab/pull/122',host=c.HOST,local=local,remote=remote,runtime_environment=c.expected_environment(remote));target=ROOT/NS/'reviewed-pilot-config.json';target.write_text(json.dumps(config,indent=2)+'\n');c.load_config(target)
    print(json.dumps(dict(status='pass',source_revision=revision,controls=len(controls),pin_sha256=k.sha(raw),gpu_executed=False)))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--register-preceding');g.add_argument('--pin-source');a=p.parse_args();register(a.register_preceding) if a.register_preceding else pin(a.pin_source)
