"""Final-only paired temporal figure; no native runtime/GPU execution."""
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE))
import compare


def main():
    data=compare.analyze(ROOT)
    if data['state']!='complete' or data['matched_closed_units']!=18:
        raise ValueError('Final temporal plot requires all18 closed matching units')
    out=ROOT/'results/packing-exact-repeat/paired-comparison'
    for name,text in compare.outputs(data).items():
        if (out/name).read_bytes()!=text.encode():raise ValueError('Comparison export differs: '+name)
    sys.path.insert(0,str(ROOT/'experiments/four-two-packing-pipeline'))
    import report
    _,exports=report.build(root=ROOT,result=ROOT/'results/packing-exact-repeat')
    for name,raw in exports.items():
        if (ROOT/'results/packing-exact-repeat'/name).read_bytes()!=raw:raise ValueError('Scientific export differs: '+name)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={1:'#0072B2',64:'#D55E00',1152:'#009E73'}
    markers={1:'o',64:'s',1152:'D'}
    fig,axes=plt.subplots(1,2,figsize=(11,4.6),sharey=True)
    limit=max(1.25,max(abs(100*r[c+'_fractional_change']) for r in data['rows'] for c in ('wall','cuda_event'))*1.15)
    for ax,clock,title in zip(axes,('wall','cuda_event'),('Wall clock','CUDA events')):
        for pool,offset in ((1,-.16),(64,0),(1152,.16)):
            rows=[r for r in data['rows'] if r['pool']==pool]
            ax.scatter([r['seed']-7700+offset for r in rows],
                [100*r[clock+'_fractional_change'] for r in rows],
                color=colors[pool],marker=markers[pool],s=46,label=f'Pool {pool}',zorder=3)
        ax.axhline(0,color='#333333',linewidth=.8)
        for y in (-1,1):ax.axhline(y,color='#777777',linestyle='--',linewidth=1)
        ax.set(title=title,xlabel='Matched input seed',xticks=range(1,7),xticklabels=range(7701,7707),ylim=(-limit,limit))
        ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Change in B/A throughput ratio (%)')
    axes[1].legend(loc='lower left',frameon=False)
    fig.suptitle('Temporal repeat of identical packing inputs and work',fontsize=14)
    fig.text(.5,.015,'18 paired conditions; dashed lines: chosen ±1% descriptive tolerance. No independent-sample CI or adoption claim.',ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.94))
    dest=ROOT/'results/packing-exact-repeat/figures';dest.mkdir(parents=True,exist_ok=True)
    png=dest/'paired-temporal-change.png';svg=dest/'paired-temporal-change.svg'
    fig.savefig(png,dpi=180);fig.savefig(svg);plt.close(fig)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    metadata=dict(scope='Final closed paired repeats only; change=(repeat B/A)/(original B/A)-1; same inputs are not additional independent seeds',
        matplotlib_version=matplotlib.__version__,analysis_sha256=sha(HERE/'compare.py'),plot_sha256=sha(Path(__file__)),
        comparison_sha256=sha(out/'comparison.json'),points_per_panel=18,panels=2,
        png_sha256=sha(png),svg_sha256=sha(svg),rows=data['rows'])
    (dest/'paired-temporal-change.json').write_text(json.dumps(metadata,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(png=str(png),points_per_panel=18,panels=2)))


if __name__=='__main__':main()
