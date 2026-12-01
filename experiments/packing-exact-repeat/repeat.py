"""Explicit exact-input repeat using the unchanged finite scientific coordinator."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
sha=lambda data:hashlib.sha256(data).hexdigest()
canonical=lambda d:json.dumps(d,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def compare(parent,record):
    fields={name:parent.get(name)==record.get(name) for name in (
        'study_id','mode','pool','seed','public_proof','plan_sha256','immutable_source_hashes',
        'compiled_codegen','loaded_schema','environment','source_recipe')}
    def references(r):
        return [p[side]['reference_output_sha256'] for p in r['periods'] for side in ('pre_validation','validation')]
    fields['reference_output_hashes']=references(parent)==references(record)
    keys=('index','backend','pool','replay_bursts','graph_replays','reset_calls','norm_calls','normalized_rows','modeled_xr_bytes')
    fields['fixed_work_order']=[{n:p[n] for n in keys} for p in parent['periods']]==[{n:p[n] for n in keys} for p in record['periods']]
    fields['graph_geometry']={n:g.get('canonical_geometry_sha256') for n,g in parent.get('graphs',{}).items()}=={n:g.get('canonical_geometry_sha256') for n,g in record.get('graphs',{}).items()}
    fields['headroom']=record.get('resources',{}).get('after_all_capture',{}).get('free_bytes',0)>=4*(1<<30)
    fields['closed_exact']=record.get('status')=='measured' and record.get('supervisor_closed') is True and record.get('gate_passed') is True
    return dict(all_matched=all(fields.values()),fields=fields)


def prepare(config_path,pin_path,pin_sha256=None):
    plan=json.loads((HERE/'plan.json').read_bytes())
    if plan.get('registered') is not True:raise ValueError('registered=false; no repeat submission')
    pin_bytes=pin_path.read_bytes()
    if not pin_sha256 or sha(pin_bytes)!=pin_sha256:raise ValueError('Explicit published repeat pin hash differs')
    pin=json.loads(pin_bytes)
    if pin['cohort_id']!=plan['cohort_id'] or pin['plan_sha256']!=sha((HERE/'plan.json').read_bytes()):raise ValueError('Repeat registration differs')
    def blob(revision,name):
        return subprocess.run(['git','-C',str(ROOT),'cat-file','blob',revision+':'+name],check=True,capture_output=True,timeout=30).stdout
    for name,digest in pin['controller'].items():
        if sha((ROOT/name).read_bytes())!=digest or sha(blob(pin['source_revision'],name))!=digest:raise ValueError('Repeat wrapper source changed: '+name)
    parent={}
    for name,digest in pin['parent_records'].items():
        raw=(ROOT/name).read_bytes()
        if sha(raw)!=digest or raw!=blob(plan['parent_data_revision'],name):raise ValueError('Frozen original record changed: '+name)
        d=json.loads(raw)
        if d['status']!='measured' or d['supervisor_closed'] is not True:raise ValueError('Original cohort not closed')
        parent[d['mode'],d['pool'],d['seed']]=d
    sys.path.insert(0,str(ROOT/'experiments/four-two-packing-pipeline'))
    c=importlib.import_module('campaign');k=importlib.import_module('protocol');base=k.load_plan()
    config,binding,evidence=c.prepare_binding(base,config_path,'timing')
    if (binding['public_proof']['pipeline_pin_sha256']!=plan['base_pipeline_pin_sha256']
            or binding['public_proof']['timing_pin_sha256']!=plan['base_timing_pin_sha256']
            or binding['timing']['replay_bursts_per_period']!=79
            or config['remote']['output_dir']!=plan['remote_output_dir']
            or set(parent)!=set(c.jobs(base))):raise ValueError('Repeat differs from unchanged scientific protocol')
    if not str(config['local']['results_dir']).endswith('/results/packing-exact-repeat/collected'):
        raise ValueError('Repeat data must have its own output namespace')
    for key,record in parent.items():
        k.validate_completed_record(base,record,mode=key[0],pool=key[1],seed=key[2],replay_bursts_per_period=79)
        if record['public_proof']!=binding['public_proof'] or not compare(record,record)['all_matched']:
            raise ValueError('Original cohort proof or numerical/headroom gates differ')
    state,_=c.stage_paths(config,'timing')
    for path in (state/'attempts').glob('*/receipt.json'):
        receipt=json.loads(path.read_bytes())
        if receipt['phase']=='accepted':
            record=json.loads((path.parent/'downloaded/record.json').read_bytes());wanted=compare(parent[record['mode'],record['pool'],record['seed']],record)
            stored=json.loads((path.parent/'PARENT_COMPARISON.json').read_bytes())
            if stored['comparison']!=wanted or not wanted['all_matched']:raise ValueError('Prior repeat comparison is missing or failed')
    return plan,pin,c,k,base,config,binding,evidence,parent


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--pin',type=Path,required=True)
    p.add_argument('--pin-sha256',required=True);p.add_argument('--run',action='store_true');args=p.parse_args()
    plan,pin,c,k,base,config,binding,evidence,parent=prepare(args.config,args.pin,args.pin_sha256)
    if not args.run:
        print(json.dumps(dict(status='verified_cpu_only',cohort_id=plan['cohort_id'],units=len(parent),gpu_submitted=False)));return
    def runner(request,cfg,*,capture_dir):
        result=c.ssh_unit(request,cfg,capture_dir=capture_dir)
        if result['returncode']==0 and not result['timed_out']:
            files=c.unpack(result['stdout']);_,record=c.accept_transport(base,cfg,binding,evidence,request['mode'],request['pool'],request['seed'],files)
            original=parent[record['mode'],record['pool'],record['seed']];comparison=compare(original,record)
            c.write_json(capture_dir/'PARENT_COMPARISON.json',dict(cohort_id=plan['cohort_id'],parent_record_sha256=pin['parent_records']['results/four-two-packing-pipeline/collected/timing/records/'+c.key(record['mode'],record['pool'],record['seed'])+'.json'],parent_record_canonical_sha256=sha(canonical(original)),record_sha256=sha(files['record.json']),comparison=comparison))
            if not comparison['all_matched']:
                c.write_json(Path(cfg['local']['state_dir'])/'PAUSED',dict(reason='Exact-input parent comparison failed; preserve this unit and stop next submission'))
        return result
    result,code=c.run_campaign(base,args.config,'timing',runner=runner)
    print(json.dumps(dict(cohort_id=plan['cohort_id'],**result)));raise SystemExit(code)


if __name__=='__main__':main()
