"""CPU-only explicit S1 registration/pinning; never connects to GPU/native host."""
import argparse,copy,json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];NS='experiments/memory-query-policy-v2';BASE=ROOT/'results/memory-query-policy-v2'
sys.path.insert(0,str(ROOT/NS));import protocol as k
import native_proof
import campaign as c

def registration(revision,write=False):
    if re.fullmatch('[a-f0-9]{40}',revision) is None:raise ValueError('Exact complete parent publication required')
    candidate=copy.deepcopy(k.load_plan());prior=candidate['sampler_diagnostic']['preceding_diagnostic'];path=ROOT/prior['path']
    raw=path.read_bytes();candidate['registered']=True;candidate['gpu_runtime_implemented']=True
    prior.update(sha256=k.sha(raw),publication_revision=revision)
    if any(candidate['sampler_diagnostic'].get(name) is not None for name in ('native_qualification_sha256','native_qualification_publication_revision')):
        raise ValueError('S1 cannot reset an existing native proof')
    k.require_registered(candidate);proof=native_proof.closed_midpoint(candidate,ROOT,published=lambda rev,name:c.git(ROOT,'cat-file','blob',rev+':'+name))
    if write:k.PLAN_PATH.write_text(json.dumps(candidate,indent=2)+'\n')
    return dict(stage='S1_registration',written=write,parent=proof,scope='Source registration only; GPU path still requires native proof')

def pin_source(revision,label="S1"):
    if re.fullmatch("[A-Za-z0-9-]{1,24}",label) is None:raise ValueError("Safe explicit source episode required")
    plan=k.load_plan();k.require_registered(plan)
    native_proof.closed_midpoint(plan,ROOT,published=lambda rev,name:c.git(ROOT,'cat-file','blob',rev+':'+name))
    source={}
    for name in k.CONTROL_NAMES:
        raw=(ROOT/name).read_bytes()
        if c.git(ROOT,'cat-file','blob',revision+':'+name)!=raw:raise ValueError('Uncommitted or different S1 control: '+name)
        source[name]=k.sha(raw)
    pin=dict(schema_version=1,study_id=plan['study_id'],qualification_revision=revision,
        plan_sha256=k.sha(k.PLAN_PATH.read_bytes()),prior_ablation_summary_sha256=plan['registration']['prior_ablation_summary_sha256'],controller=source)
    BASE.mkdir(parents=True,exist_ok=True);raw=(json.dumps(pin,indent=2)+'\n').encode()
    for name in ('PIPELINE_PIN_'+label+'.json','PIPELINE_PIN.json'):
        path=BASE/name
        if name!='PIPELINE_PIN.json' and path.exists() and path.read_bytes()!=raw:raise ValueError('Preserve existing different source pin: '+name)
        path.write_bytes(raw)
    k.pipeline_pin_identity(plan,BASE/('PIPELINE_PIN_'+label+'.json'))
    old=json.loads((ROOT/'results/four-physical-c-buffer-pipeline/transport/timing/campaign-config.json').read_bytes())
    local={name:str(ROOT/'results/current-four-physical-qualification'/filename) for name,filename in dict(source_pin='SOURCE_PIN.json',build_manifest='BUILD_MANIFEST.json',ablation_summary='summary.json',matched_audit='MATCHED_PREDECESSOR.json',source_identity='SOURCE_IDENTITY.json').items()}
    local.update(pipeline_pin=str(BASE/('PIPELINE_PIN_'+label+'.json')),timing_pin=None,pilot_record=None,state_dir=str(ROOT/'.lab/memory-query-policy-v2/native-coordinator'),results_dir=str(BASE/'native-collected'))
    remote=old['remote'];remote.update(pipeline_pin='/root/Data/h100-vllm034-cu126/qualification-inputs/memory-query-policy-v2-20261202/PIPELINE_PIN_'+label+'.json',timing_pin=None,output_dir='/root/Data/h100-vllm034-cu126/qualification/memory-query-policy-v2-native-'+label+'-20261202')
    config=dict(schema_version=1,reviewed=True,review_url='https://github.com/hyscodebase/h100-rmsnorm-lab/pull/118',host=c.HOST,local=local,remote=remote,runtime_environment=c.expected_environment(remote))
    target=ROOT/NS/'reviewed-native-config.json';target.write_text(json.dumps(config,indent=2)+'\n');c.load_config(target)
    return dict(stage='S1_source_pin',revision=revision,controller_files=len(source),pin_sha256=k.sha(raw),scope='No native qualification or GPU work')

def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--parent-publication');g.add_argument('--pin-source');p.add_argument('--write-registration',action='store_true');p.add_argument('--label',default='S1');a=p.parse_args()
    result=registration(a.parent_publication,a.write_registration) if a.parent_publication else pin_source(a.pin_source,a.label);print(json.dumps(result))

if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError) as exc:print(json.dumps(dict(state='refused',type=type(exc).__name__,reason=str(exc))));raise SystemExit(1)
