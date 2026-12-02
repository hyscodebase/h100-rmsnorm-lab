"""Read durable native checkpoints only; no extra GPU or sensor query."""
from pathlib import Path
import argparse,datetime,json,shlex,subprocess
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'results/memory-query-policy-v2'
parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=('pilot','timing'),default='timing');args=parser.parse_args()
cfg=json.loads((ROOT/('experiments/memory-query-policy-v2/reviewed-'+args.stage+'-config.json')).read_bytes())
state=Path(cfg['local']['state_dir'])/args.stage;receipts=[]
for p in (state/'attempts').glob('*/receipt.json'):
    d=json.loads(p.read_bytes());d['_file']=str(p);receipts.append(d)
receipts.sort(key=lambda d:d.get('started_utc',''));active=[d for d in receipts if d['phase']=='started']
result=dict(captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),closed_original_units=0,closed_new_units=sum(d['phase']=='accepted' for d in receipts),attempts=len(receipts),scope='Durable measured-period points only; no time-weighted or whole-session utilization claim')
selected=(active or receipts)[-1] if receipts else None
if selected:
    request=json.loads(Path(selected['_file']).with_name('request.json').read_bytes());path=request['unit_dir']+'/record.json'
    code='''from pathlib import Path
import json,statistics,sys
p=Path(sys.argv[1]);out={'status':'no_durable_checkpoint'}
if p.exists():
 d=json.loads(p.read_bytes());out={k:d.get(k) for k in ['status','seed','pool','last_checkpoint_utc','supervisor_closed']};out['periods_finished']=len(d.get('periods',[]));out['active_period']={k:v for k,v in d.get('active_period',{}).items() if k!='pre_validation'}
 out['resources']=d.get('resources',{}).get('after_complete') or d.get('resources',{}).get('after_all_capture')
 blocks=d.get('periods',[]) or [s for c in d.get('pilot_conditions',[]) for s in c.get('samples',[])]
 out['pilot_samples_finished']=sum(len(c.get('samples',[])) for c in d.get('pilot_conditions',[]))
 pts=[s for q in blocks for s in q.get('telemetry',{}).get('samples',[]) if s.get('status')=='valid']
 u=[s['utilization_percent'] for s in pts if type(s.get('utilization_percent')) in (int,float)];m=[s['memory_used_bytes'] for s in pts if type(s.get('memory_used_bytes')) is int]
 out.update(valid_points=len(pts),valid_points_by_profile={name:sum(s.get('sample_profile')==name for s in pts) for name in ('full_scalar','omit_memory_info')},memory_observation_points=len(m),utilization_point_median=statistics.median(u) if u else None,peak_point_memory_bytes=max(m) if m else None)
print(json.dumps(out))
'''
    q=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',cfg['host'],shlex.join([cfg['remote']['primary_prefix']+'/bin/python','-B','-',path])],input=code.encode(),capture_output=True,timeout=25)
    result.update(returncode=q.returncode,stderr=q.stderr.decode());result['checkpoint']=json.loads(q.stdout) if q.returncode==0 else q.stdout.decode()
folder=BASE/'monitoring';folder.mkdir(exist_ok=True);name=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json';(folder/name).write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
