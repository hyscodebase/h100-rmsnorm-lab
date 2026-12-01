"""CPU-only draft design and work-count contract. Not a GPU runtime capability."""
import json
import math
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent

def load_plan():
    plan=json.loads((HERE/'design.json').read_bytes())
    if (plan['workload']['rows']!=[512,2048] or plan['workload']['width']!=4096
            or plan['workload']['persistent_output_bytes']!=72*(1<<30)
            or plan['workload']['pools']!=[1,64,1152] or plan['timing']['units']!=18
            or plan['timing']['periods_per_unit']!=8 or plan['timing']['total_periods']!=144):
        raise ValueError('Draft paired workload changed')
    seeds=plan['timing']['seeds']
    if seeds!=list(range(7801,7807)):raise ValueError('Fresh seed grid changed')
    for seed in seeds:
        order=plan['timing']['orders'][str(seed)]
        if (sorted(order['pool_order'])!=[1,64,1152] or sorted(order['row_order'])!=[512,2048]
                or any(order['backend_order_by_rows'][str(rows)] not in ('ABBA','BAAB') for rows in (512,2048))):
            raise ValueError('Paired unit order is incomplete')
    return plan


def require_registered(plan):
    if plan['registered'] is not True:raise ValueError('registered=false: no GPU runtime path')
    raise ValueError('Draft has no implemented source-pin/native capability gate')


def period_order(plan,seed):
    order=plan['timing']['orders'][str(seed)]
    return [(rows,backend) for rows in order['row_order'] for backend in order['backend_order_by_rows'][str(rows)]]


def work(rows,bursts):
    if rows not in (512,2048) or type(bursts) is not int or bursts<=0:raise ValueError('Invalid row/work count')
    calls=bursts*8*1152
    return dict(rows=rows,replay_bursts=bursts,graph_replays=bursts*8,reset_calls=calls,norm_calls=calls,
        normalized_rows=calls*rows,modeled_xr_bytes=calls*rows*4096*16)


def calibrate(conditions):
    keys={(c['rows'],c['backend'],c['pool']) for c in conditions}
    if len(conditions)!=12 or keys!={(m,b,p) for m in (512,2048) for b in 'AB' for p in (1,64,1152)}:
        raise ValueError('Twelve unique pilot conditions required')
    medians=[]
    for c in conditions:
        samples=c['samples']
        if len(samples)!=5 or any(s.get('replay_count')!=8 or any(
                type(s.get(k)) not in (int,float) or not math.isfinite(s[k]) or s[k]<=0
                for k in ('cuda_event_seconds','wall_seconds')) for s in samples):
            raise ValueError('Five finite positive R8 samples required')
        medians.append(dict(rows=c['rows'],backend=c['backend'],pool=c['pool'],
            median_cuda_event_seconds=statistics.median(s['cuda_event_seconds'] for s in samples),
            median_wall_seconds=statistics.median(s['wall_seconds'] for s in samples)))
    counts={}
    for rows in (512,2048):
        subset=[c for c in medians if c['rows']==rows]
        count=math.ceil(30/min(c['median_cuda_event_seconds'] for c in subset))
        if count*max(c['median_wall_seconds'] for c in subset)>90:raise ValueError('Row-size wall cap exceeded')
        counts[str(rows)]=count
        for c in subset:
            c.update(projected_cuda_event_seconds=count*c['median_cuda_event_seconds'],
                projected_wall_seconds=count*c['median_wall_seconds'])
    return dict(replay_bursts_by_rows=counts,condition_projections=medians)
