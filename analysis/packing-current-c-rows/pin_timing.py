"""Freeze timing work only from a positively closed, literally published pilot."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
NS = 'experiments/packing-current-c-rows'
BASE = ROOT/'results/packing-current-c-rows'
sys.path.insert(0,str(ROOT/NS))
import protocol as k
import campaign as c
import contract


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot-publication',required=True)
    a=p.parse_args()
    plan=k.load_plan();k.require_registered(plan)
    cfg,binding,evidence=c.prepare_binding(plan,ROOT/NS/'reviewed-pilot-config.json','pilot')
    records=c.resume_records(plan,cfg,binding,evidence,'pilot')
    if len(records)!=1:raise ValueError('Exactly one accepted pilot is required')
    record=next(iter(records.values()))
    path=BASE/'collected/pilot/records/pilot-s8400.json';raw=path.read_bytes()
    relative=path.relative_to(ROOT).as_posix()
    if json.loads(raw)!=record or c.git(ROOT,'cat-file','blob',a.pilot_publication+':'+relative)!=raw:
        raise ValueError('Pilot must match accepted and literal published bytes')
    k.validate_completed_record(plan,record,mode='pilot',pool=None,seed=8400)
    if record['status']!='qualified' or record['supervisor_returncode']!=0 or record['gate_passed'] is not True:
        raise ValueError('Pilot must close positively before timing')
    calibration=contract.calibrate(record['pilot_conditions'])
    proof=record['public_proof']
    pin=dict(schema_version=1,study_id=k.STUDY_ID,state='frozen',
        plan_sha256=k.sha(k.PLAN_PATH.read_bytes()),eligibility_sha256=proof['eligibility_sha256'],
        pilot_seed=8400,pool_sizes=[1,64,1152],row_sizes=[512,2048],
        pilot_record_path=relative,pilot_record_sha256=k.sha(raw),
        pilot_publication_revision=a.pilot_publication,pilot_public_proof=proof,
        calibration=calibration,reset_codegen={n:record['compiled_codegen'][n] for n in ('reset_m512','reset_m2048')})
    target=BASE/'TIMING_PIN.json';data=(json.dumps(pin,indent=2,sort_keys=True)+'\n').encode()
    if target.exists() and target.read_bytes()!=data:raise ValueError('Preserve different existing timing pin')
    target.write_bytes(data)
    k.validate_timing_pin(plan,target,eligibility_sha256=proof['eligibility_sha256'])
    cfg['local'].update(timing_pin=str(target),pilot_record=str(path))
    cfg['remote']['timing_pin']='/root/Data/h100-vllm034-cu126/qualification-inputs/paired-current-c-rows-20261202/TIMING_PIN.json'
    config=ROOT/NS/'reviewed-timing-config.json';config.write_text(json.dumps(cfg,indent=2)+'\n')
    _,timing,_=c.prepare_binding(plan,config,'timing')
    print(json.dumps(dict(status='pass',timing_pin_sha256=k.sha(data),calibration=calibration,
        public_proof_matches=timing['public_proof']['timing_pin_sha256']==k.sha(data),gpu_executed=False)))


if __name__=='__main__':main()
