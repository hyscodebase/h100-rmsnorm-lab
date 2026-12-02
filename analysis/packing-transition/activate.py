"""Local exact-source pin and pilot config; never contacts the native host."""
import argparse,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];NS='experiments/packing-transition';BASE=ROOT/'results/packing-transition'
sys.path.insert(0,str(ROOT/NS));import protocol as k
import campaign as c

def pin_source(revision):
    plan=k.load_plan();k.require_registered(plan)
    if not re.fullmatch('[a-f0-9]{40}',revision):raise ValueError('Literal40-hex source revision required')
    k.verify_positive_prerequisite(plan)
    controller={}
    for name in k.CONTROL_NAMES:
        raw=(ROOT/name).read_bytes()
        if c.git(ROOT,'cat-file','blob',revision+':'+name)!=raw:raise ValueError('Source control differs from publication: '+name)
        controller[name]=k.sha(raw)
    pin=dict(schema_version=1,study_id=plan['study_id'],qualification_revision=revision,
        plan_sha256=k.sha(k.PLAN_PATH.read_bytes()),prior_ablation_summary_sha256=plan['registration']['prior_ablation_summary_sha256'],controller=controller)
    BASE.mkdir(parents=True,exist_ok=True);path=BASE/'PIPELINE_PIN.json';raw=(json.dumps(pin,indent=2)+'\n').encode()
    if path.exists() and path.read_bytes()!=raw:raise ValueError('Preserve existing different source pin')
    path.write_bytes(raw);k._pipeline_pin(ROOT,path,plan)
    old=json.loads((ROOT/'experiments/packing-midpoint/reviewed-pilot-config.json').read_bytes())
    prior=ROOT/'results/current-two-physical-qualification'
    local={name:str(prior/file) for name,file in dict(source_pin='SOURCE_PIN.json',build_manifest='BUILD_MANIFEST.json',ablation_summary='summary.json',matched_audit='MATCHED_PREDECESSOR.json',source_identity='SOURCE_IDENTITY.json').items()}
    local.update(pipeline_pin=str(path),timing_pin=None,pilot_record=None,state_dir=str(ROOT/'.lab/packing-transition/coordinator'),results_dir=str(ROOT/'.lab/packing-transition/collected'))
    remote=old['remote'];remote.update(pipeline_pin='/root/Data/h100-vllm034-cu126/qualification-inputs/paired-transition-20261202/PIPELINE_PIN.json',timing_pin=None,output_dir='/root/Data/h100-vllm034-cu126/qualification/paired-transition-four-two-packing-20261202')
    config=dict(schema_version=1,reviewed=True,review_url='https://github.com/hyscodebase/h100-rmsnorm-lab/pull/120',host=c.HOST,local=local,remote=remote,runtime_environment=c.expected_environment(remote))
    target=ROOT/NS/'reviewed-pilot-config.json';target.write_text(json.dumps(config,indent=2)+'\n');c.load_config(target)
    print(json.dumps(dict(status='pass',source_revision=revision,controls=len(controller),pin_sha256=k.sha(raw),scope='Local registered source pin only. No native or GPU action.')))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--pin-source',required=True);a=p.parse_args();pin_source(a.pin_source)
