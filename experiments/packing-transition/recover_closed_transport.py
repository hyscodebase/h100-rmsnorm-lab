"""Explicit, read-only re-download of one closed unit; never runs a GPU CLI.

The original failed local transport is retained byte-for-byte under
original-failure/. A new accepted receipt describes the successful download,
not a successful original SSH connection. Frozen scientific controllers stay
unchanged. Run --fetch, inspect its evidence, then --accept explicitly.
"""
import argparse
import base64
import json
from pathlib import Path
import shlex
import subprocess

import campaign as c
import protocol as k

REMOTE = r'''
import base64,fcntl,hashlib,io,json,os,pathlib,stat,sys,tarfile
q=json.loads(base64.b64decode(sys.argv[1],validate=True));P=pathlib.Path
unit=P(q['unit_dir']);lab=P(q['lab']);sha=lambda p:hashlib.sha256(P(p).read_bytes()).hexdigest()
assert unit.resolve()==unit and unit.is_relative_to(P('/root/Data/h100-vllm034-cu126/qualification'))
lock=P(os.environ.get('TMPDIR') or '/tmp')/f'rmsnorm-vllm-{os.getuid()}.lock'
fd=os.open(lock,os.O_RDWR|os.O_NOFOLLOW|os.O_CLOEXEC)
s=os.fstat(fd);n=lock.stat(follow_symlinks=False)
assert stat.S_ISREG(s.st_mode) and s.st_uid==os.getuid() and (s.st_dev,s.st_ino)==(n.st_dev,n.st_ino)
fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
def check():
 for category in ('controller','dependency_controller','source_files'):
  for name,digest in q[category].items(): assert sha(lab/name)==digest,name
 for name,digest in q['input_files'].items(): assert sha(name)==digest,name
check()
record=json.loads((unit/'record.json').read_bytes());transport=json.loads((unit/'transport.json').read_bytes())
assert record['supervisor_closed'] is True and record['supervisor_returncode']==0
assert record['status']=='measured' and record['gate_passed'] is True
assert transport['cli_returncode']==0 and transport['timed_out'] is False
names=['cli.stdout','cli.stderr','transport.json','record.json']
artifact=unit/'record-artifacts';assert artifact.is_dir() and not artifact.is_symlink()
names+=['record-artifacts/'+p.name for p in sorted(artifact.iterdir())]
data={};total=0
for name in names:
 p=unit/name;assert p.is_file() and not p.is_symlink()
 content=p.read_bytes();total+=len(content)
 assert len(content)<=q['max_member'] and total<=q['max_archive']
 data[name]=content
check()
for name,content in data.items(): assert (unit/name).read_bytes()==content,name
buf=io.BytesIO()
with tarfile.open(fileobj=buf,mode='w:gz') as archive:
 for name,content in data.items():
  info=tarfile.TarInfo(name);info.size=len(content);info.mode=0o644
  archive.addfile(info,io.BytesIO(content))
sys.stdout.buffer.write(buf.getvalue())
'''


def context(config_path, attempt):
    plan=k.load_plan()
    config,binding,evidence=c.prepare_binding(plan,config_path,'timing')
    state,canonical=c.stage_paths(config,'timing')
    attempt=Path(attempt).resolve()
    if attempt.parent != (state/'attempts').resolve() or attempt.is_symlink():
        raise ValueError('Recovery target is not an original local timing attempt')
    original=attempt/'original-failure'
    receipt=json.loads(((original if original.exists() else attempt)/'receipt.json').read_bytes())
    if (receipt['phase']!='aborted' or receipt.get('error') !=
            'ValueError: SSH/transport failure; preserve uncertain remote progress without retry'):
        raise ValueError('Only a closed local SSH transport failure may be reconciled')
    job=(receipt['mode'],receipt['pool'],receipt['seed'])
    request=c.request_for(plan,config,binding,*job)
    if json.loads((attempt/'request.json').read_bytes())!=request:
        raise ValueError('Original request differs from frozen binding')
    if json.loads((state/'binding.json').read_bytes())!=binding:
        raise ValueError('Original campaign binding changed')
    return plan,config,binding,evidence,attempt,receipt,job,request,canonical


def validate(ctx):
    plan,config,binding,evidence,attempt,receipt,job,request,canonical=ctx
    recovery=attempt/'recovery'
    status=json.loads((recovery/'ssh.json').read_bytes())
    if status!={'returncode':0,'timed_out':False}:
        raise ValueError('Recovery download did not close successfully')
    expected=[request['python'],'-c',REMOTE,base64.b64encode(k.canonical(request)).decode('ascii')]
    if json.loads((recovery/'command.json').read_bytes())['remote_argv']!=expected:
        raise ValueError('Recovery command differs from read-only downloader')
    files=c.unpack((recovery/'ssh.stdout.tar.gz').read_bytes())
    code,record=c.accept_transport(plan,config,binding,evidence,*job,files)
    if code!=0 or record['status']!='measured':
        raise ValueError('Recovery does not authenticate a successful closed unit')
    return files,record


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--attempt',type=Path,required=True)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--fetch',action='store_true')
    group.add_argument('--accept',action='store_true')
    group.add_argument('--verify',action='store_true')
    args=parser.parse_args();ctx=context(args.config,args.attempt)
    plan,config,binding,evidence,attempt,receipt,job,request,canonical=ctx
    with c.local_lock(Path(config['local']['state_dir'])):
        recovery=attempt/'recovery'
        if args.fetch:
            recovery.mkdir(exist_ok=False)
            remote=[request['python'],'-c',REMOTE,base64.b64encode(k.canonical(request)).decode('ascii')]
            argv=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes','-o','ConnectTimeout=12',
                  '-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3',config['host'],shlex.join(remote)]
            c.write_json(recovery/'command.json',dict(argv=argv,remote_argv=remote,started_utc=c.now(),gpu_cli_executed=False))
            timed_out=False;code=None
            with (recovery/'ssh.stdout.tar.gz').open('xb') as out,(recovery/'ssh.stderr').open('xb') as err:
                try: code=subprocess.run(argv,stdout=out,stderr=err,timeout=90).returncode
                except subprocess.TimeoutExpired: timed_out=True
            c.write_json(recovery/'ssh.json',dict(returncode=code,timed_out=timed_out))
        files,record=validate(ctx)
        if args.accept:
            original=attempt/'original-failure';original.mkdir(exist_ok=False)
            names=('receipt.json','request.json','ssh.json','ssh.stdout.tar.gz','ssh.stderr')
            original_hashes={}
            for name in names:
                data=(attempt/name).read_bytes();c.atomic(original/name,data);original_hashes[name]=k.sha(data)
            target=canonical/(c.key(*job)+'.json')
            if target.exists(): raise ValueError('Canonical unit already exists; no overwrite')
            for name in ('ssh.json','ssh.stdout.tar.gz','ssh.stderr'):
                c.atomic(attempt/name,(recovery/name).read_bytes())
            for name,data in files.items(): c.atomic(attempt/'downloaded'/name,data)
            c.atomic(target,files['record.json'])
            reconciliation=dict(schema_version=1,accepted_utc=c.now(),original_failure_sha256=original_hashes,
                downloader_sha256=k.sha(Path(__file__).read_bytes()),gpu_cli_reexecuted=False,
                explanation='Original SSH failed after remote public-supervisor closure. This accepted receipt is a later read-only download of the original unchanged unit. Original failure bytes retained.',
                recovery_sha256={p.name:k.sha(p.read_bytes()) for p in recovery.iterdir() if p.is_file()})
            c.write_json(attempt/'RECONCILIATION.json',reconciliation)
            receipt.update(phase='accepted',finished_utc=c.now(),cli_returncode=0,outcome=record['status'],
                files_sha256={n:k.sha(v) for n,v in files.items()},
                transport_sha256={n:k.sha((attempt/n).read_bytes()) for n in ('request.json','ssh.json','ssh.stdout.tar.gz','ssh.stderr')},
                execution_status='Closed original remote unit recovered by later read-only download; original failed SSH retained in original-failure/',
                original_transport_error=receipt.pop('error'))
            c.write_json(attempt/'receipt.json',receipt)
        if args.verify:
            rec=json.loads((attempt/'RECONCILIATION.json').read_bytes())
            if rec['gpu_cli_reexecuted'] is not False or rec['downloader_sha256']!=k.sha(Path(__file__).read_bytes()):
                raise ValueError('Recovery provenance differs')
            for name,digest in rec['original_failure_sha256'].items():
                if k.sha((attempt/'original-failure'/name).read_bytes())!=digest: raise ValueError('Original failure changed')
            for name,digest in rec['recovery_sha256'].items():
                if k.sha((recovery/name).read_bytes())!=digest: raise ValueError('Recovery evidence changed')
            c.resume_records(plan,config,binding,evidence,'timing')
        print(json.dumps(dict(status='pass',action='fetch' if args.fetch else 'accept' if args.accept else 'verify',
            job=job,record_sha256=k.sha(files['record.json']),supervisor_closed=record['supervisor_closed'],gpu_cli_reexecuted=False)))


if __name__=='__main__': main()
