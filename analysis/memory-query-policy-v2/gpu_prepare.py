"""Actual CPU/source/native-proof preparation for GPU pilot; no GPU execution."""
import argparse,base64,json,shlex,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/memory-query-policy-v2'
sys.path.insert(0,str(ROOT/'experiments/memory-query-policy-v2'))
import protocol as k
import native_proof
k.require_registered(k.load_plan())
k.verify_positive_prerequisite(k.load_plan())
native_proof.check(k.load_plan(),ROOT,k.CONTROL_NAMES,published=lambda rev,name:subprocess.check_output(['git','cat-file','blob',rev+':'+name],cwd=ROOT))
parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('pilot','timing'),default='pilot');args=parser.parse_args();stage=args.stage
cfg=json.loads((ROOT/('experiments/memory-query-policy-v2/reviewed-'+stage+'-config.json')).read_bytes());head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()
inputs={cfg['remote']['pipeline_pin']:base64.b64encode(Path(cfg['local']['pipeline_pin']).read_bytes()).decode()}
if stage=='timing':inputs[cfg['remote']['timing_pin']]=base64.b64encode(Path(cfg['local']['timing_pin']).read_bytes()).decode()
payload=base64.b64encode(json.dumps(dict(config=cfg,checkout=head,input_base64=inputs,stage=stage)).encode()).decode()
code='''import base64,fcntl,json,os,stat,subprocess,sys,types,time
from pathlib import Path
q=json.loads(base64.b64decode(sys.argv[1]));cfg=q['config'];os.environ.update(cfg['runtime_environment']);lab=Path(cfg['remote']['lab']);started=time.time();fd=os.open('/tmp/rmsnorm-vllm-0.lock',os.O_RDWR|os.O_NOFOLLOW)
try:
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 def git(*args):return subprocess.run(['git','-C',str(lab),*args],capture_output=True,check=True,timeout=100)
 if git('status','--porcelain').stdout:raise ValueError('Native source is not clean')
 git('fetch','origin','codex/h100-memory-query-policy-20261202');git('switch','--detach',q['checkout'])
 for name,encoded in q['input_base64'].items():
  path=Path(name);path.parent.mkdir(parents=True,exist_ok=True);raw=base64.b64decode(encoded)
  if path.exists() and path.read_bytes()!=raw:raise ValueError('Existing different S2 input retained')
  path.write_bytes(raw)
 sys.path.insert(0,str(lab/'experiments/memory-query-policy-v2'));import protocol as k
 args=types.SimpleNamespace(**cfg['remote'],mode=q['stage'],seed=8200 if q['stage']=='pilot' else 8201,pool=None if q['stage']=='pilot' else 1)
 token=k.prepare(k.load_plan(),args);proof=k.require_gpu_prepared(token,k.load_plan())
 if 'torch' in sys.modules or 'triton' in sys.modules:raise ValueError('Preparation imported GPU framework')
 print(json.dumps(dict(status='pass',mode=q['stage'],native_head=git('rev-parse','HEAD').stdout.decode().strip(),public_proof=proof,gpu_execution=False,
  started_unix=started,finished_unix=time.time(),scope='Actual S2 CPU/source/build/native-proof GPU prepared capability only. No Torch/Triton import, CUDA context/allocation/replay or new GPU result. S2 changed only two native-proof plan metadata fields; actual Linux CPU tests belong to preserved S1 source/preflight.')))
finally:os.close(fd)
'''
bootstrap="import json,sys;message=json.load(sys.stdin);sys.argv=['source-preflight',message['payload']];exec(message['code'])"
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',cfg['host'],shlex.join([cfg['remote']['primary_prefix']+'/bin/python','-B','-c',bootstrap])],input=json.dumps(dict(payload=payload,code=code)).encode(),capture_output=True,timeout=180)
out=BASE/'preflight';out.mkdir(parents=True,exist_ok=True);(out/('gpu-'+stage+'-S2.json')).write_bytes(p.stdout);(out/('gpu-'+stage+'-S2.stderr')).write_bytes(p.stderr)
if p.returncode:print(p.stdout.decode());print(p.stderr.decode());raise SystemExit(p.returncode)
d=json.loads(p.stdout);print(json.dumps({key:d[key] for key in ('status','mode','native_head','gpu_execution','scope')}))
