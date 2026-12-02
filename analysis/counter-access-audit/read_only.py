"""Capture permission metadata only; no CUDA, NVML or profiler execution."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

ROOT=Path(__file__).resolve().parents[2]
CODE='''from pathlib import Path
from datetime import datetime,timezone
import fcntl,json,os,shutil,stat,subprocess
result={'captured_utc':datetime.now(timezone.utc).isoformat(),'euid':os.geteuid(),
 'scope':'Read-only /proc capability/UID/driver metadata and shared lock; no CUDA, NVML or profiler execution'}
caps={}
for line in Path('/proc/self/status').read_text().splitlines():
 if line.startswith(('CapEff:','CapBnd:')):
  k,v=line.split(':',1);caps[k]=v.strip()
result.update(capabilities=caps,cap_sys_admin_effective_in_current_user_namespace=bool(int(caps['CapEff'],16)&(1<<21)),
 uid_map=Path('/proc/self/uid_map').read_text(),gid_map=Path('/proc/self/gid_map').read_text(),
 profiling_parameter_lines=[s for s in Path('/proc/driver/nvidia/params').read_text().splitlines() if 'profil' in s.lower()],
 driver_version_text=Path('/proc/driver/nvidia/version').read_text(),ncu_in_path=shutil.which('ncu'))
fd=os.open('/tmp/rmsnorm-vllm-0.lock',os.O_RDWR|os.O_NOFOLLOW)
try:
 info=os.fstat(fd)
 if not stat.S_ISREG(info.st_mode) or info.st_uid!=os.getuid():raise ValueError('Shared lock owner/type differs')
 try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);result['shared_lock_available']=True
 except BlockingIOError:result['shared_lock_available']=False
finally:os.close(fd)
env=dict(os.environ,GIT_CONFIG_COUNT='1',GIT_CONFIG_KEY_0='safe.directory',GIT_CONFIG_VALUE_0='/root/Data/h100-vllm034-cu126/lab')
result['native_head']=subprocess.check_output(['git','-C','/root/Data/h100-vllm034-cu126/lab','rev-parse','HEAD'],env=env,text=True).strip()
print(json.dumps(result))
'''


def main():
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    folder=ROOT/'results/counter-access-audit'/stamp
    folder.mkdir(parents=True,exist_ok=False)
    command=['ssh','-S','none','-o','ControlMaster=no','-o','BatchMode=yes','-o','ConnectTimeout=12',
        'traithon-h100',shlex.join(['/root/Data/h100-vllm034-cu126/env/bin/python','-B','-'])]
    (folder/'request.py').write_text(CODE)
    q=subprocess.run(command,input=CODE.encode(),capture_output=True,timeout=25)
    (folder/'stdout.json').write_bytes(q.stdout);(folder/'stderr.txt').write_bytes(q.stderr)
    receipt=dict(command=command,returncode=q.returncode,scope='Permission metadata only; not a profiling authorization or counter measurement',
        request_sha256=hashlib.sha256(CODE.encode()).hexdigest(),stdout_sha256=hashlib.sha256(q.stdout).hexdigest(),
        stderr_sha256=hashlib.sha256(q.stderr).hexdigest(),collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (folder/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    if q.returncode:raise ValueError('Read-only SSH audit failed; raw bytes preserved')
    data=json.loads(q.stdout)
    print(json.dumps(dict(status='read_only_snapshot',folder=folder.relative_to(ROOT).as_posix(),observation=data)))


if __name__=='__main__':main()
