"""CPU-only draft design and work-count contract. Not a GPU runtime capability."""
import json
import math
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent

def validate_operator(spec):
    expected_cpp=dict(kind='qualified_vllm_cpp',extension_sha256='86163ea37b6c491815470e3852d2584b203eb18842a6273ed81fbe109500e32a',operator='torch.ops._C.fused_add_rms_norm',upstream_revision='62d4bc3c7e33b1b6c906e233e6af2d3506c482ca')
    expected_four=dict(num_warps=4,n_regs=56,n_spills=0,artifact_sha256={'ptx':'ac601b1dd41c57f847889a55345f36456d15fd89bb81fe0443a89ae06a3d7410','cubin':'495862213228f5dc88854ae3b31d76e86f38dd6f77e0843e368d053b2cf12873'})
    if (spec.get('A')!=expected_cpp or spec.get('B')!=expected_four or spec.get('B_source')!='experiments/current-four-physical-qualification/candidate_kernel.py'
            or spec.get('source_changes_allowed') is not False or spec.get('timed_current_C') is not True or spec.get('C_reference_and_timed_operator_must_match') is not True
            or spec.get('C_reference_elf_sha256')!=expected_cpp['extension_sha256']):raise ValueError('Qualified C/four source/role identity differs')

def load_plan():
    plan=json.loads((HERE/'design.json').read_bytes())
    if (plan['workload']['rows']!=[512,2048] or plan['workload']['width']!=4096
            or plan['workload']['persistent_output_bytes']!=72*(1<<30)
            or plan['workload']['pools']!=[1,64,1152] or plan['timing']['units']!=18
            or plan['timing']['periods_per_unit']!=8 or plan['timing']['total_periods']!=144):
        raise ValueError('Draft paired workload changed')
    validate_operator(plan['operator'])
    seeds=plan['timing']['seeds']
    if seeds!=list(range(8401,8407)):raise ValueError('Fresh seed grid changed')
    for seed in seeds:
        order=plan['timing']['orders'][str(seed)]
        if (sorted(order['pool_order'])!=[1,64,1152] or sorted(order['row_order'])!=[512,2048]
                or any(order['backend_order_by_rows'][str(rows)] not in ('ABBA','BAAB') for rows in (512,2048))):
            raise ValueError('Paired unit order is incomplete')
    return plan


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
