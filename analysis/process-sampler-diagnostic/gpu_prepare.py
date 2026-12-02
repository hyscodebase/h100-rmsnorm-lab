"""Actual CPU/source/native-proof preparation for GPU pilot; no GPU execution."""
import base64,json,shlex,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/process-sampler-diagnostic'
cfg=json.loads((ROOT/'experiments/process-sampler-diagnostic/reviewed-pilot-config.json').read_bytes());head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip()
payload=base64.b64encode(json.dumps(dict(config=cfg,checkout=head,pin_base64=base64.b64encode(Path(cfg['local']['pipeline_pin']).read_bytes()).decode())).encode()).decode()
code='''import base64,fcntl,json,os,stat,subprocess,sys,types,time
from pathlib import Path
q=json.loads(base64.b64decode(sys.argv[1]));cfg=q['config'];os.environ.update(cfg['runtime_environment']);lab=Path(cfg['remote']['lab']);started=time.time();fd=os.open('/tmp/rmsnorm-vllm-0.lock',os.O_RDWR|os.O_NOFOLLOW)
try:
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 def git(*args):return subprocess.run(['git','-C',str(lab),*args],capture_output=True,check=True,timeout=100)
 if git('status','--porcelain').stdout:raise ValueError('Native source is not clean')
 git('fetch','origin','codex/h100-process-sampler-20261201');git('switch','--detach',q['checkout'])
 path=Path(cfg['remote']['pipeline_pin']);path.parent.mkdir(parents=True,exist_ok=True);raw=base64.b64decode(q['pin_base64'])
 if path.exists() and path.read_bytes()!=raw:raise ValueError('Existing different S2 source pin retained')
 path.write_bytes(raw);sys.path.insert(0,str(lab/'experiments/process-sampler-diagnostic'));import protocol as k
 args=types.SimpleNamespace(**cfg['remote'],mode='pilot',seed=7900,pool=None)
 token=k.prepare(k.load_plan(),args);proof=k.require_gpu_prepared(token,k.load_plan())
 if 'torch' in sys.modules or 'triton' in sys.modules:raise ValueError('Preparation imported GPU framework')
 print(json.dumps(dict(status='pass',mode='pilot',native_head=git('rev-parse','HEAD').stdout.decode().strip(),public_proof=proof,gpu_execution=False,
  started_unix=started,finished_unix=time.time(),scope='Actual S2 CPU/source/build/native-proof GPU prepared capability only. No Torch/Triton import, CUDA context/allocation/replay or new GPU result. S2 changed only two native-proof plan metadata fields; actual82 Linux CPU tests belong to preserved S1b source.')))
finally:os.close(fd)
'''
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',cfg['host'],shlex.join([cfg['remote']['primary_prefix']+'/bin/python','-B','-',payload])],input=code.encode(),capture_output=True,timeout=180)
out=BASE/'preflight';out.mkdir(parents=True,exist_ok=True);(out/'gpu-pilot-S2.json').write_bytes(p.stdout);(out/'gpu-pilot-S2.stderr').write_bytes(p.stderr)
if p.returncode:print(p.stdout.decode());print(p.stderr.decode());raise SystemExit(p.returncode)
d=json.loads(p.stdout);print(json.dumps({key:d[key] for key in ('status','mode','native_head','gpu_execution','scope')}))
