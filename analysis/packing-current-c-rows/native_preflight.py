"""Locked actual server CPU/source/build preparation; no GPU framework import."""
import argparse,base64,json,shlex,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];NS='experiments/packing-current-c-rows';BASE=ROOT/'results/packing-current-c-rows'
sys.path.insert(0,str(ROOT/NS));import protocol as k
import campaign as c

def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',choices=('pilot','timing'),default='pilot');p.add_argument('--preceding-cohort-root',required=True);args=p.parse_args()
    k.require_registered(k.load_plan());k.verify_positive_prerequisite(k.load_plan())
    prior=Path(args.preceding_cohort_root).resolve();summary=json.loads((prior/'results/packing-transition/summary.json').read_bytes())
    if (summary.get('dataset_state')!='complete' or summary.get('successful_timing_units')!=18 or summary.get('observed_admitted_periods')!=144):raise ValueError('Preceding GPU cohort is not fully closed')
    prior_cfg=json.loads((prior/'experiments/packing-transition/reviewed-timing-config.json').read_bytes())
    receipts=[json.loads(x.read_bytes()) for x in (Path(prior_cfg['local']['state_dir'])/'timing/attempts').glob('*/receipt.json')]
    if len(receipts)!=18 or any(x.get('phase')!='accepted' for x in receipts):raise ValueError('Preceding local coordinator still has unclosed or unaccepted work')
    stage=args.stage;path=ROOT/NS/('reviewed-'+stage+'-config.json');cfg,binding,_=c.prepare_binding(k.load_plan(),path,stage)
    head=c.git(ROOT,'rev-parse','HEAD').decode().strip()
    inputs={cfg['remote']['pipeline_pin']:base64.b64encode(Path(cfg['local']['pipeline_pin']).read_bytes()).decode()}
    if stage=='timing':inputs[cfg['remote']['timing_pin']]=base64.b64encode(Path(cfg['local']['timing_pin']).read_bytes()).decode()
    payload=base64.b64encode(json.dumps(dict(config=cfg,checkout=head,input_base64=inputs,stage=stage)).encode()).decode()
    code='''import base64,fcntl,json,os,stat,subprocess,sys,time,types
from pathlib import Path
q=json.loads(base64.b64decode(sys.argv[1]));cfg=q['config'];os.environ.update(cfg['runtime_environment']);lab=Path(cfg['remote']['lab']);started=time.time();fd=os.open('/tmp/rmsnorm-vllm-0.lock',os.O_RDWR|os.O_NOFOLLOW)
try:
 info=os.fstat(fd)
 if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid():raise ValueError('Shared lock owner/type differs')
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 def git(*args):return subprocess.run(['git','-C',str(lab),*args],capture_output=True,check=True,timeout=120)
 if git('status','--porcelain').stdout:raise ValueError('Native checkout has local source changes')
 git('fetch','origin','codex/h100-packing-current-c-rows-20261202');git('switch','--detach',q['checkout'])
 for name,encoded in q['input_base64'].items():
  path=Path(name);path.parent.mkdir(parents=True,exist_ok=True);raw=base64.b64decode(encoded)
  if path.exists() and path.read_bytes()!=raw:raise ValueError('Preserve different existing input pin')
  path.write_bytes(raw)
 test=None
 if q['stage']=='pilot':
  result=subprocess.run([cfg['remote']['primary_prefix']+'/bin/python','-B','-m','unittest','discover','-s','experiments/packing-current-c-rows','-p','test_*.py','-q'],cwd=lab,capture_output=True,text=True,timeout=90)
  test=dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
  if result.returncode:print(json.dumps(dict(status='cpu_failed',cpu=test)));raise SystemExit(1)
 sys.path.insert(0,str(lab/'experiments/packing-current-c-rows'));import protocol as k
 a=types.SimpleNamespace(**cfg['remote'],mode=q['stage'],seed=8400 if q['stage']=='pilot' else 8401,pool=None if q['stage']=='pilot' else 1)
 token=k.prepare(k.load_plan(),a);proof=k.require_prepared(token,k.load_plan())
 if 'torch' in sys.modules or 'triton' in sys.modules:raise ValueError('CPU preparation imported GPU framework')
 print(json.dumps(dict(status='pass',stage=q['stage'],native_head=git('rev-parse','HEAD').stdout.decode().strip(),cpu=test,public_proof=proof,gpu_execution=False,started_unix=started,finished_unix=time.time(),scope='Actual Linux CPU/source/build prepared capability only; no Torch/Triton import, CUDA allocation/replay or GPU performance proof')))
finally:os.close(fd)
'''
    bootstrap="import json,sys;message=json.load(sys.stdin);sys.argv=['preflight',message['payload']];exec(message['code'])"
    run=subprocess.run(['ssh','-S','none','-o','ControlMaster=no','-o','BatchMode=yes','-o','ConnectTimeout=12',cfg['host'],shlex.join([cfg['remote']['primary_prefix']+'/bin/python','-B','-c',bootstrap])],input=json.dumps(dict(payload=payload,code=code)).encode(),capture_output=True,timeout=240)
    out=BASE/'preflight';out.mkdir(parents=True,exist_ok=True);(out/('native-'+stage+'.json')).write_bytes(run.stdout);(out/('native-'+stage+'.stderr')).write_bytes(run.stderr)
    if run.returncode:print(run.stdout.decode());print(run.stderr.decode());raise SystemExit(run.returncode)
    observed=json.loads(run.stdout)
    if observed['public_proof']!=binding['public_proof']:raise ValueError('Actual native proof differs from local binding')
    print(json.dumps({key:observed[key] for key in ('status','stage','native_head','cpu','gpu_execution','scope')}))

if __name__=='__main__':main()
