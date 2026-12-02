"""Final-only figures from all 18 audited sampler diagnostic units."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'results/memory-query-policy-v2'
sys.path.insert(0,str(ROOT/'experiments/memory-query-policy-v2'))
import report


def main():
    summary,exports=report.build(root=ROOT)
    if summary['dataset_state']!='complete' or summary['successful_timing_units']!=18 or summary['observed_admitted_periods']!=72:
        raise ValueError('Final figures require 18 closed units and 72 measured periods')
    for name,raw in exports.items():
        if (BASE/name).read_bytes()!=raw:raise ValueError('Scientific export differs: '+name)
    import diagnostic
    expected=diagnostic.build()
    for name,raw in expected.items():
        if (BASE/'diagnostic-audit'/name).read_bytes()!=raw:raise ValueError('Diagnostic export differs: '+name)
    primary=list(csv.DictReader(io.StringIO(exports['primary.csv'].decode())))
    periods=list(csv.DictReader(io.StringIO(expected['periods.csv'].decode())))
    if len(primary)!=18 or any(p['complete']!='True' for p in primary) or len(periods)!=72:
        raise ValueError('Figure population differs')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={1:'#0072B2',64:'#D55E00',1152:'#009E73'}
    markers={1:'o',64:'s',1152:'D'};offsets={1:-.16,64:0,1152:.16}
    destination=BASE/'figures';destination.mkdir(exist_ok=True)
    images={}
    def save(fig,stem):
        for suffix in ('png','svg'):
            path=destination/(stem+'.'+suffix)
            fig.savefig(path,**({'dpi':180} if suffix=='png' else {}))
            images[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.8),sharey=True)
    values=[100*(float(p[clock+'_ratio_B_over_A'])-1) for p in primary for clock in ('wall','cuda')]
    limits=(min(-1.3,min(values)-.25),max(.8,max(values)+.25))
    for ax,(clock,title) in zip(axes,(('wall','Wall clock'),('cuda','CUDA events'))):
        for pool in colors:
            selected=[p for p in primary if int(p['pool'])==pool]
            ax.scatter([int(p['seed'])-8200+offsets[pool] for p in selected],
                [100*(float(p[clock+'_ratio_B_over_A'])-1) for p in selected],
                color=colors[pool],marker=markers[pool],s=45,label=f'Pool {pool}',zorder=3)
        ax.axhline(0,color='#333333',linewidth=.8)
        ax.axhline(-1,color='#777777',linestyle='--',linewidth=1)
        ax.set(title=title,xlabel='Matched input seed',xticks=range(1,7),xticklabels=range(8201,8207),ylim=limits)
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Omitted / full-query throughput change (%)')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),ncol=3,frameon=False)
    fig.suptitle('H100 2048x4096 BF16, 72 GiB: full vs omitted memory queries',fontsize=13)
    fig.text(.5,.02,'18 paired seed/pool conditions per panel. Dashed line: frozen B/A >= 0.99 throughput component.\n'
             'Coverage, lifecycle, exactness and headroom are separate requirements. One H100; descriptive points, no population CI.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.095,1,.86));save(fig,'paired-query-throughput')

    fig,axes=plt.subplots(1,2,figsize=(11,5),sharey=True)
    metrics=(('common_operational_eligible','Common 3-field operational criterion'),
             ('strict_operational_eligible','Original full-memory operational criterion'))
    for ax,(metric,title) in zip(axes,metrics):
        for index,backend in enumerate(('A','B')):
            counts=[sum(p[metric]=='True' for p in periods if p['backend']==backend and int(p['pool'])==pool) for pool in colors]
            x=[n+(-.18 if index==0 else .18) for n in range(3)]
            bars=ax.bar(x,counts,width=.34,color=('#0072B2' if backend=='A' else '#D55E00'),label=('Full queries A' if backend=='A' else 'Omit memory B'))
            ax.bar_label(bars,labels=[f'{n}/12' for n in counts],padding=3,fontsize=9)
        ax.set(title=title,xticks=range(3),xticklabels=['Pool '+str(pool) for pool in colors],ylim=(0,14),yticks=range(0,13,2))
        ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    axes[0].set_ylabel('Measured periods satisfying component')
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.91),ncol=2,frameon=False)
    fig.suptitle('H100 2048x4096 BF16, 72 GiB: common vs full-memory coverage',fontsize=13)
    fig.text(.5,.025,'12 periods per method/pool: 6 matched seeds x 2 periods. Counts are descriptive, with no independent-trial model.\n'
             'The narrower criterion requires all 36 B common-field periods plus all 18 paired rates and correctness/headroom.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.1,1,.86));save(fig,'query-coverage-components')
    manifest=dict(scope='Final descriptive fully audited 18-unit/72-period cohort; no exclusions or independent-sample CI',
        summary_sha256=hashlib.sha256((BASE/'summary.json').read_bytes()).hexdigest(),
        diagnostic_sha256=hashlib.sha256(expected['inventory.json']).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        images_sha256=images,matplotlib_version=matplotlib.__version__,throughput_points_per_panel=18,
        coverage_periods=72,visual_qa_completed=False)
    (destination/'FIGURE_MANIFEST.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(status='pass',throughput_points_per_panel=18,coverage_periods=72,images=list(images))))


if __name__=='__main__':main()
