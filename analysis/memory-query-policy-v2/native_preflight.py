"""Actual Linux CPU/source/build check under the shared GPU lock; no GPU work."""
import base64,json,shlex,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/memory-query-policy-v2'
sys.path.insert(0,str(ROOT/'experiments/memory-query-policy-v2'))
import protocol as k
k.require_registered(k.load_plan())
k.verify_positive_prerequisite(k.load_plan())
cfg=json.loads((ROOT/'experiments/memory-query-policy-v2/reviewed-native-config.json').read_bytes())
head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT).decode().strip();pin_raw=Path(cfg['local']['pipeline_pin']).read_bytes()
payload=base64.b64encode(json.dumps(dict(config=cfg,checkout=head,pin_base64=base64.b64encode(pin_raw).decode())).encode()).decode()
code='''import base64,fcntl,json,os,stat,subprocess,sys,time,types
from pathlib import Path
q=json.loads(base64.b64decode(sys.argv[1]));cfg=q['config'];env={**os.environ,**cfg['runtime_environment']};os.environ.update(cfg['runtime_environment']);lab=Path(cfg['remote']['lab']);started=time.time()
lock=Path('/tmp/rmsnorm-vllm-0.lock');fd=os.open(lock,os.O_RDWR|os.O_NOFOLLOW)
try:
 info=os.fstat(fd)
 if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid():raise ValueError('Wrong shared-lock ownership')
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
 def git(*args):return subprocess.run(['git','-C',str(lab),*args],env=env,capture_output=True,check=True,timeout=100)
 if git('status','--porcelain').stdout:raise ValueError('Native checkout has local source changes')
 fetch=git('fetch','origin','codex/h100-memory-query-policy-20261202');switch=git('switch','--detach',q['checkout'])
 path=Path(cfg['remote']['pipeline_pin']);path.parent.mkdir(parents=True,exist_ok=True);raw=base64.b64decode(q['pin_base64'])
 if path.exists() and path.read_bytes()!=raw:raise ValueError('Preserve different existing S1 pin')
 path.write_bytes(raw)
 p=subprocess.run([cfg['remote']['primary_prefix']+'/bin/python','-B','-m','unittest','discover','-s','experiments/memory-query-policy-v2','-p','test_*.py'],cwd=lab,env=env,capture_output=True,text=True,timeout=60)
 if p.returncode:print(json.dumps(dict(status='cpu_failed',cpu_returncode=p.returncode,cpu_stdout=p.stdout,cpu_stderr=p.stderr)));raise SystemExit(1)
 sys.path.insert(0,str(lab/'experiments/memory-query-policy-v2'));import protocol as k
 args=types.SimpleNamespace(**cfg['remote'],mode='sampler-native',seed=8200,pool=None)
 prepared=k.prepare(k.load_plan(),args);proof=k.require_prepared(prepared,k.load_plan())
 if 'torch' in sys.modules or 'triton' in sys.modules:raise ValueError('CPU/source-only preparation imported a CUDA-capable framework')
 print(json.dumps(dict(status='pass',started_unix=started,finished_unix=time.time(),native_head=git('rev-parse','HEAD').stdout.decode().strip(),
  cpu_returncode=p.returncode,cpu_stdout=p.stdout,cpu_stderr=p.stderr,public_proof=proof,gpu_execution=False,
  git_fetch_stdout=fetch.stdout.decode(),git_fetch_stderr=fetch.stderr.decode(),git_switch_stdout=switch.stdout.decode(),git_switch_stderr=switch.stderr.decode(),
  scope='Actual Linux CPU tests and source/build narrow sampler-native prepared capability; no native NVML reader, Torch/Triton import, explicit CUDA context/allocation/replay or GPU performance experiment')))
finally:os.close(fd)
'''
p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=12',cfg['host'],shlex.join([cfg['remote']['primary_prefix']+'/bin/python','-B','-',payload])],input=code.encode(),capture_output=True,timeout=220)
out=BASE/'preflight';out.mkdir(parents=True,exist_ok=True);(out/'native-CURRENT.json').write_bytes(p.stdout);(out/'native-CURRENT.stderr').write_bytes(p.stderr)
if p.returncode:print(p.stdout.decode());print(p.stderr.decode());raise SystemExit(p.returncode)
d=json.loads(p.stdout);print(json.dumps({key:d[key] for key in ('status','native_head','cpu_returncode','cpu_stderr','gpu_execution','scope')}))
