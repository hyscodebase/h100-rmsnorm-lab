"""Final-only descriptive juxtaposition; cohorts are never pooled as trials."""
import argparse,csv,hashlib,io,json,math,statistics,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/packing-transition/across-cohorts'
COHORTS=(('packing-row-factorial',512,7801,'experiments/packing-row-factorial/report.py'),
         ('packing-midpoint-continuation',1024,8001,'experiments/packing-midpoint-continuation/report.py'),
         ('packing-transition',768,8301,'experiments/packing-transition/report.py'))
sha=lambda raw:hashlib.sha256(raw).hexdigest()
SCOPE=('Descriptive juxtaposition of three separately registered matched cohorts. Different seed grids and collection episodes remain separate; no pooling, independent-sample CI, universal row threshold, isolated hardware cause or serving/default claim. The resumed1024cohort retains its11+7episode boundary and excludes its6interrupted periods. Full-memory telemetry failures still block original operational preference.')

def gain(value):
    value=float(value)
    if not math.isfinite(value) or value<=0:raise ValueError('Finite positive paired throughput ratio required')
    return 100*(1/value-1)

def csv_bytes(rows):
    out=io.StringIO();w=csv.DictWriter(out,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows);return out.getvalue().encode()

def build():
    current=json.loads((ROOT/'results/packing-transition/summary.json').read_bytes())
    if current.get('dataset_state')!='complete' or current.get('successful_timing_units')!=18 or current.get('observed_admitted_periods')!=144:
        raise ValueError('Cross-cohort final analysis requires all18new units/144periods')
    rows,groups,cohorts,inputs=[],[],[],{}
    for name,small,seed0,report in COHORTS:
        checked=subprocess.run([sys.executable,'-B',report,'--verify'],cwd=ROOT,capture_output=True,text=True,timeout=90)
        if checked.returncode:raise ValueError('Scientific reconstruction failed: '+name+' '+checked.stderr)
        base=ROOT/'results'/name;raw=(base/'summary.json').read_bytes();s=json.loads(raw);inputs[str((base/'summary.json').relative_to(ROOT))]=sha(raw)
        if s.get('dataset_state')!='complete' or s.get('successful_timing_units')!=18 or s.get('observed_admitted_periods')!=144:
            raise ValueError('Every compared cohort must be complete')
        data=(base/'primary.csv').read_bytes();inputs[str((base/'primary.csv').relative_to(ROOT))]=sha(data)
        primary=list(csv.DictReader(io.StringIO(data.decode())))
        expected={(size,pool,seed) for size in (small,2048) for pool in (1,64,1152) for seed in range(seed0,seed0+6)}
        if len(primary)!=36 or {(int(r['rows']),int(r['pool']),int(r['seed'])) for r in primary}!=expected or any(r['complete']!='True' for r in primary):
            raise ValueError('Per-cohort pair population differs')
        cohort_rows=[]
        for r in primary:
            row=dict(cohort=name,rows=int(r['rows']),pool=int(r['pool']),seed=int(r['seed']),
                wall_four_over_two_gain_percent=gain(r['wall_ratio_B_over_A']),cuda_four_over_two_gain_percent=gain(r['cuda_ratio_B_over_A']),
                original_complete_telemetry=r['telemetry_complete']=='True',episode=r.get('episode') or 'single_registered_episode')
            cohort_rows.append(row);rows.append(row)
        for size in (small,2048):
            for pool in (1,64,1152):
                selected=[r for r in cohort_rows if r['rows']==size and r['pool']==pool]
                item=next(r for r in s['recommendations'] if r['rows']==size and r['pool']==pool)
                g=dict(cohort=name,rows=size,pool=pool,n=len(selected),four_packing_5percent_performance_component=item['all_six_reciprocal_ratios_at_least_1_05'],
                    original_registered_criterion_eligible=item['eligible'],original_preferred_packing=item['preferred_packing'])
                for clock in ('wall','cuda'):
                    values=[r[clock+'_four_over_two_gain_percent'] for r in selected]
                    g.update({clock+'_median':statistics.median(values),clock+'_minimum':min(values),clock+'_maximum':max(values)})
                groups.append(g)
        cohorts.append(dict(name=name,small_rows=small,seeds=list(range(seed0,seed0+6)),units=18,periods=144,
            measured_cuda_event_seconds=s['total_admitted_cuda_event_seconds'],measured_period_wall_seconds=s['total_admitted_period_wall_seconds'],
            source=s['source'],scientific_verification=checked.stdout))
    inventory=dict(scope=SCOPE,cohorts=cohorts,total_distinct_completed_units=54,total_measured_periods=432,paired_rate_points=108,
        measured_cuda_event_seconds=sum(c['measured_cuda_event_seconds'] for c in cohorts),
        measured_period_wall_seconds=sum(c['measured_period_wall_seconds'] for c in cohorts),groups=groups,
        input_sha256=inputs,analysis_sha256=sha(Path(__file__).read_bytes()))
    text='# 별도로 등록한 세 패킹 비교 자료의 병렬 정리\n\n'
    text+=SCOPE+'\n\n| Cohort | Rows | Pool | Matched n | Four/two wall gain median [min,max] % | Event gain median [min,max] % | Four >=5% performance component | Original operational eligibility |\n| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |\n'
    for g in groups:
        fmt=lambda c:f"{g[c+'_median']:.3f} [{g[c+'_minimum']:.3f},{g[c+'_maximum']:.3f}]"
        text+=f"| {g['cohort']} | {g['rows']} | {g['pool']} | {g['n']} | {fmt('wall')} | {fmt('cuda')} | {g['four_packing_5percent_performance_component']} | {g['original_registered_criterion_eligible']} |\n"
    text+='\nThe2048-row anchor is shown separately for each cohort. Different seeds are not paired across cohorts, R8bursts do not enlarge independent n, and no interpolation or exact transition threshold is inferred. One H100/frozen implementations; the repeated anchor is descriptive. Source hashes and all cohort timing/selection scopes remain in inventory.json.\n'
    outputs={'inventory.json':json.dumps(inventory,indent=2,sort_keys=True).encode()+b'\n','pairs.csv':csv_bytes(rows),'groups.csv':csv_bytes(groups),'README.md':text.encode()}
    outputs['SHA256SUMS']=''.join(sha(raw)+'  '+name+'\n' for name,raw in sorted(outputs.items())).encode()
    return outputs

def plot(outputs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=list(csv.DictReader(io.StringIO(outputs['pairs.csv'].decode())));colors=['#0072B2','#D55E00','#009E73'];offsets=[-.19,0,.19];positions={512:0,768:1,1024:2,2048:3}
    fig,axes=plt.subplots(2,3,figsize=(13,8),sharex=True,sharey=True)
    for i,(clock,label) in enumerate((('wall','Wall clock'),('cuda','CUDA events'))):
        for j,pool in enumerate((1,64,1152)):
            ax=axes[i,j]
            for c,(name,small,seed0,_) in enumerate(COHORTS):
                selected=[r for r in rows if r['cohort']==name and int(r['pool'])==pool]
                ax.scatter([positions[int(r['rows'])]+offsets[c]+.015*(int(r['seed'])-seed0-2.5) for r in selected],
                    [float(r[clock+'_four_over_two_gain_percent']) for r in selected],color=colors[c],s=24,alpha=.85,label=str(small)+'/2048 cohort',zorder=3)
            ax.axhline(5,color='#666666',linestyle='--',linewidth=1);ax.axhline(0,color='#333333',linewidth=.8)
            ax.set(title=f'{label} | Pool {pool}',xticks=range(4),xticklabels=[512,768,1024,2048]);ax.grid(axis='y',alpha=.2)
    for ax in axes[:,0]:ax.set_ylabel('Four / two throughput gain (%)')
    for ax in axes[-1]:ax.set_xlabel('Active rows')
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,frameon=False)
    fig.suptitle('H10072GiB: separately matched packing cohorts, all108paired points per clock',fontsize=13)
    fig.text(.5,.02,'Each cohort/size/pool has six inputs;2048anchors remain separate. Different cohort seeds are not cross-paired or pooled.\nDashed5% is a performance component; full telemetry/correctness gates still apply. No universal threshold, hardware-cause or population CI.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.08,1,.89));folder=BASE/'figures';folder.mkdir(parents=True,exist_ok=True);hashes={}
    for ext in ('png','svg'):
        p=folder/('separate-cohort-packing-gains.'+ext);fig.savefig(p,**({'dpi':180} if ext=='png' else {}));hashes[p.name]=sha(p.read_bytes())
    plt.close(fig)
    (folder/'FIGURE_MANIFEST.json').write_text(json.dumps(dict(images_sha256=hashes,inventory_sha256=sha(outputs['inventory.json']),script_sha256=sha(Path(__file__).read_bytes()),visual_qa_completed=False,scope=SCOPE),indent=2,sort_keys=True)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify',action='store_true');p.add_argument('--plot',action='store_true');a=p.parse_args();outputs=build()
    if a.verify:
        for name,raw in outputs.items():
            if (BASE/name).read_bytes()!=raw:raise ValueError('Cross-cohort export differs: '+name)
    else:
        BASE.mkdir(parents=True,exist_ok=True)
        for name,raw in outputs.items():(BASE/name).write_bytes(raw)
    if a.plot:plot(outputs)
    print(json.dumps(dict(status='pass',cohorts=3,closed_units=54,periods=432,paired_points=108,pooled_inference=False)))

if __name__=='__main__':main()
