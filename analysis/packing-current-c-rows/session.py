"""Local status/pause/resume and exact owned-supervisor stop; no GPU submission."""
import argparse,json,shlex,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];NS='experiments/packing-current-c-rows'
sys.path.insert(0,str(ROOT/NS));import campaign as c

def context(stage):
    config,_=c.load_config(ROOT/NS/('reviewed-'+stage+'-config.json'));state=Path(config['local']['state_dir']);receipts=[]
    for path in (state/(stage+'/attempts')).glob('*/receipt.json'):
        row=json.loads(path.read_bytes());row['_path']=str(path);receipts.append(row)
    return config,state,sorted(receipts,key=lambda row:row.get('started_utc',''))

def main():
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True)
    for name in ('status','pause','resume','stop'):g.add_argument('--'+name,action='store_true')
    p.add_argument('--stage',choices=('pilot','timing'),default='timing');args=p.parse_args();config,state,receipts=context(args.stage);marker=state/'PAUSED'
    if args.pause or args.stop:c.write_json(marker,dict(requested_utc=c.now(),reason='Explicit user pause/stop; no next submission'))
    if args.resume:
        with c.local_lock(state):
            if any(row.get('phase')!='accepted' for row in receipts):raise ValueError('Interrupted/uncertain unit requires explicit review and a new execution identity')
            marker.unlink(missing_ok=True)
    if args.stop:
        config,state,receipts=context(args.stage)  # Re-read after the pause marker is durable.
        active=[row for row in receipts if row.get('phase')=='started']
        if len(active)>1:raise ValueError('Ambiguous local ownership; refuse broad stop')
        if active:
            request=json.loads(Path(active[0]['_path']).with_name('request.json').read_bytes());output=request['unit_dir']+'/record.json'
            code='''import json,os,signal,sys,time
from pathlib import Path
output=sys.argv[1];script='/root/Data/h100-vllm034-cu126/lab/experiments/packing-current-c-rows/cli.py';owned=[]
for entry in Path('/proc').iterdir():
 if not entry.name.isdigit():continue
 try:argv=[value.decode() for value in (entry/'cmdline').read_bytes().split(b'\\0') if value]
 except (OSError,UnicodeError):continue
 if script in argv and 'qualify' in argv and '--output' in argv and argv[argv.index('--output')+1]==output:owned.append(int(entry.name))
if len(owned)>1:raise RuntimeError('Ambiguous public supervisor ownership')
result=dict(action='stop_exact_owned_public_supervisor',output=output,pids=owned,supervisor_absent=not owned)
if owned:
 pid=owned[0];os.kill(pid,signal.SIGTERM);deadline=time.monotonic()+12
 while Path('/proc',str(pid)).exists() and time.monotonic()<deadline:time.sleep(.1)
 result['supervisor_absent']=not Path('/proc',str(pid)).exists()
p=Path(output)
if p.exists():
 record=json.loads(p.read_bytes());result.update(closed=record.get('supervisor_closed'),status=record.get('status'),signal=record.get('supervisor_signal'))
print(json.dumps(result))
'''
            q=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',config['host'],shlex.join([config['remote']['primary_prefix']+'/bin/python','-B','-',output])],input=code.encode(),capture_output=True,timeout=25)
            c.write_json(state/'STOP_REQUEST.json',dict(returncode=q.returncode,stdout=q.stdout.decode(),stderr=q.stderr.decode(),scope='Exact current owned supervisor termination only'))
            print(q.stdout.decode());
            if q.returncode:raise ValueError('Stop command failed; retain pause marker and termination receipt')
            stopped=json.loads(q.stdout)
            if stopped.get('supervisor_absent') is not True or stopped.get('closed') is not True:
                raise ValueError('Owned supervisor termination is unconfirmed; pause marker and receipt retained')
    print(json.dumps(dict(paused=marker.exists(),closed_original_units=0,closed_new_units=sum(row['phase']=='accepted' for row in receipts),planned_new_units=1 if args.stage=='pilot' else 18,
        attempts=[{key:row.get(key) for key in ('seed','pool','phase','outcome','error')} for row in receipts],scope='Local durable receipt status; no GPU/sensor query or new submission')))

if __name__=='__main__':
    try:main()
    except (ValueError,OSError,KeyError) as exc:print(json.dumps(dict(state='refused',reason=str(exc))));raise SystemExit(1)
