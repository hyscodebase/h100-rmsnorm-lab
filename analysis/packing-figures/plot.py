"""Final-only offline figure: every registered seed/pool composite throughput pair.

Requires the complete18-unit/72-period dataset and byte-for-byte reproduction of
all frozen-reporter exports before importing Matplotlib or creating a directory.
No GPU, SSH, Git, or runtime qualification is executed by this renderer.
"""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import platform
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / 'results/four-two-packing-pipeline'
NAME = 'four-two-packing-pipeline-gains'
REPORTER_SHA256 = '5db3dfc35ba163da9d037e31a50e8256d8e65b3d8c24167a8da7fa38aa28cc4e'
COLORS = {1:'#0072B2',64:'#D55E00',1152:'#009E73'}
MARKERS = {1:'o',64:'s',1152:'D'}
SEEDS = list(range(7701,7707))
CAPTION = 'Two-physical packing B versus four-physical packing A on one H100, with unchanged current C used only for untimed exact references. Points are100*(paired B/A throughput ratio-1), separately for wall and CUDA-event clocks, six matched seeds and three pools. Both candidates retain their historical source/PTX/cubin/resource identities. Each graph contains1152reset+norm pairs; four output tensors allocate72GiB regardless of active pool. Repeated immutable BF16 sources and shared weights are copied before every norm. The +5% B criterion is B/A>=1.05; the +5% A criterion is B/A<=1/1.05 (about-4.762% on this plotted axis). Either engineering preference also needs both metrics for all six seeds, exactness, headroom and complete telemetry. No seed averages, independent-sample confidence intervals, isolated normalization, serving, HBM-bandwidth or hardware-causal claim is made. Packing changes map, per-thread work and register allocation together. Static PTX sites are not dynamic instructions. Pilot calibration is excluded.'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_final(result=RESULT):
    result = Path(result).resolve()
    require(result.is_relative_to(ROOT), 'Results must reside within this checkout')
    reporter_path = ROOT/'experiments/four-two-packing-pipeline/report.py'
    require(sha(reporter_path.read_bytes()) == REPORTER_SHA256, 'Frozen auxiliary reporter source differs')
    # The reviewed module and its dependencies are stdlib-only at import; build
    # performs local file/pin/receipt checks, with no subprocess or GPU imports.
    import sys
    sys.path.insert(0,str(ROOT/'experiments/four-two-packing-pipeline'))
    import report
    summary_data = (result/'summary.json').read_bytes()
    summary = report.strict_json(summary_data)
    require(summary.get('dataset_state') == 'complete'
            and summary.get('audit_stage') == 'all'
            and summary.get('successful_timing_units') == 18
            and summary.get('registered_timing_units') == 18
            and summary.get('observed_admitted_periods') == 72
            and summary.get('registered_periods') == 72
            and summary.get('successful_pilot_units') == 1
            and summary.get('pilot_state') == 'complete'
            and summary.get('timing_state') == 'complete',
            'Final figure requires the complete positive pilot plus18 timing units/72 periods')
    rebuilt, expected = report.build(root=ROOT,result=result)
    for name,data in expected.items():
        require((result/name).is_file() and (result/name).read_bytes() == data,
                'Frozen offline audit/export verification failed: '+name)
    require(rebuilt == summary, 'Recomputed summary differs')
    source_paths = {
        'summary':result/'summary.json','primary':result/'primary.csv',
        'nvml':result/'nvml.csv','periods':result/'periods.csv',
        'plan':ROOT/'experiments/four-two-packing-pipeline/plan.json',
        'pipeline_pin':result/'PIPELINE_PIN.json','timing_pin':result/'TIMING_PIN.json',
        'reporter':reporter_path,'plot':Path(__file__).resolve(),
    }
    source_bytes = {name:path.read_bytes() for name,path in source_paths.items()}
    rows = list(csv.DictReader(io.StringIO(source_bytes['primary'].decode())))
    expected_keys = {(pool,seed) for pool in COLORS for seed in SEEDS}
    keys = [(int(row['pool']),int(row['seed'])) for row in rows]
    require(len(rows) == 18 and len(set(keys)) == 18 and set(keys) == expected_keys,
            'Primary CSV must contain all18 unique registered seed/pool pairs')
    points = []
    for row in rows:
        require(row.get('complete') == 'True', 'Every primary pair must be complete')
        wall,event = float(row['wall_ratio_B_over_A']),float(row['cuda_ratio_B_over_A'])
        require(all(math.isfinite(value) and value > 0 for value in (wall,event)), 'Nonfinite/nonpositive throughput ratio')
        require(row.get('telemetry_complete') in ('True','False'), 'Telemetry status must be explicit')
        points.append(dict(pool=int(row['pool']),seed=int(row['seed']),
                           wall_ratio_B_over_A=wall,cuda_ratio_B_over_A=event,
                           wall_gain_percent=100*(wall-1),cuda_gain_percent=100*(event-1),
                           telemetry_complete=row['telemetry_complete']=='True'))
    points.sort(key=lambda point:(point['pool'],point['seed']))
    return summary,points,source_paths,source_bytes


def render(result=RESULT, destination=None, *, check_only=False):
    result = Path(result).resolve()
    summary,points,source_paths,source_bytes = load_final(result)
    if check_only:
        print(json.dumps(dict(status='verified_final_inputs',timing_units=18,periods=72,points_per_panel=18)))
        return
    destination = Path(destination).resolve() if destination else result/'figures'
    require(destination.is_relative_to(result), 'Figure destination must be within the verified results directory')
    previous_cache = {name:os.environ.get(name) for name in ('MPLCONFIGDIR','XDG_CACHE_HOME')}
    try:
        with tempfile.TemporaryDirectory(prefix='h100-pipeline-matplotlib-') as cache:
            os.environ['MPLCONFIGDIR'] = os.environ['XDG_CACHE_HOME'] = cache
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            from matplotlib.ticker import MaxNLocator
            style = dict(font_family='DejaVu Sans')
            with plt.rc_context({'font.family':style['font_family'],'font.size':10,
                    'axes.spines.top':False,'axes.spines.right':False,
                    'axes.edgecolor':'#888888','axes.labelcolor':'#303030',
                    'text.color':'#202020','svg.hashsalt':NAME}):
                fig,axes = plt.subplots(1,2,figsize=(13.8,6.4),sharey=True)
                offsets = {1:-0.18,64:0,1152:0.18}
                for pool in COLORS:
                    subset = [point for point in points if point['pool']==pool]
                    x = [SEEDS.index(point['seed'])+offsets[pool] for point in subset]
                    for axis,metric in zip(axes,('wall_gain_percent','cuda_gain_percent')):
                        axis.scatter(x,[point[metric] for point in subset],s=52,
                            marker=MARKERS[pool],facecolors=COLORS[pool],edgecolors='white',
                            linewidths=0.7,zorder=3,label=f'Pool {pool:,}')
                values = [point[name] for point in points for name in ('wall_gain_percent','cuda_gain_percent')]
                lower,upper = min(min(values),100*(1/1.05-1)),max(max(values),5)
                margin = max((upper-lower)*0.14,0.6)
                for axis,title in zip(axes,('Wall throughput','CUDA-event throughput')):
                    axis.axhline(0,color='#777777',linewidth=1.0,zorder=1)
                    axis.axhline(5,color='#555555',linestyle='--',linewidth=1.1,zorder=1)
                    axis.axhline(100*(1/1.05-1),color='#555555',linestyle=':',linewidth=1.1,zorder=1)
                    axis.set_ylim(lower-margin,upper+margin)
                    axis.set_xlim(-0.55,5.55)
                    axis.set_xticks(range(6),[str(seed) for seed in SEEDS])
                    axis.set_xlabel('Matched held-out seed',labelpad=9)
                    axis.set_title(title,pad=14,fontsize=12)
                    axis.yaxis.set_major_locator(MaxNLocator(nbins=7))
                    axis.grid(axis='y',color='#e5e5e5',linewidth=.7,zorder=0)
                axes[0].set_ylabel('Two packing B vs four packing A gain (%)\nPositive values favor B',labelpad=10)
                handles = [Line2D([],[],linestyle='',marker=MARKERS[pool],markersize=7,
                    markerfacecolor=COLORS[pool],markeredgecolor='white',label=f'Pool {pool:,}') for pool in COLORS]
                handles += [Line2D([],[],color='#777777',linewidth=1,label='Equal throughput (0%)'),
                            Line2D([],[],color='#555555',linestyle='--',linewidth=1.1,label='Chosen B advantage (+5%)'),
                            Line2D([],[],color='#555555',linestyle=':',linewidth=1.1,label='Chosen A advantage (+5%)')]
                fig.suptitle('Reset + RMSNorm: two packing B versus four packing A',fontsize=16,fontweight='bold',y=.97)
                fig.text(.5,.905,'One H100 | BF16 2,048 x 4,096 | 72 GiB allocated across both implementations',
                         ha='center',fontsize=10,color='#505050')
                fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.17),ncol=3,
                           frameon=False,fontsize=9.2,columnspacing=1.8)
                coverage = ', '.join(f'P{pool}: {sum(p["telemetry_complete"] for p in points if p["pool"]==pool)}/6'
                                     for pool in COLORS)
                fig.text(.07,.125,'Every point is one seed/pool pair; no seed averages or confidence intervals. '+
                         'Complete NVML units: '+coverage+'.',fontsize=9,color='#505050')
                fig.text(.07,.089,'Synthetic repeated-source reset + norm composite: the same immutable X/R sources are copied before every norm.',
                         fontsize=9,color='#505050')
                fig.text(.07,.053,'Chosen thresholds alone are insufficient. No pure warp-count, register-pressure, production-engine or measured DRAM-bandwidth claim.',
                         fontsize=9,color='#505050')
                fig.subplots_adjust(left=.075,right=.985,bottom=.34,top=.80,wspace=.16)
                destination.mkdir(parents=True,exist_ok=True)
                with tempfile.TemporaryDirectory(prefix='.render-',dir=destination) as temporary:
                    stage = Path(temporary)
                    png,svg = stage/(NAME+'.png'),stage/(NAME+'.svg')
                    fig.savefig(png,dpi=200,facecolor='white',metadata={'Description':CAPTION})
                    fig.savefig(svg,facecolor='white',metadata={'Date':None,'Title':'Reset + RMSNorm paired throughput gains','Description':CAPTION})
                    plt.close(fig)
                    metadata = dict(schema_version=1,study_id=summary['study_id'],generated_utc=datetime.now(timezone.utc).isoformat(),
                        source_files={name:dict(path=path.relative_to(ROOT).as_posix(),sha256=sha(source_bytes[name]))
                                      for name,path in source_paths.items()},
                        input_verification='All frozen offline reporter exports reproduced byte-for-byte; local source/pin/receipt/artifact audit, no Git/SSH/runtime re-execution',
                        input_inventory_entries=len(summary['inputs_sha256']),
                        source_summary_sha256=sha(source_bytes['summary']),source_primary_sha256=sha(source_bytes['primary']),
                        source_nvml_sha256=sha(source_bytes['nvml']),script_sha256=sha(source_bytes['plot']),
                        python_version=platform.python_version(),matplotlib_version=matplotlib.__version__,
                        caption=CAPTION,points=points,points_per_panel=18,panels=['wall_gain_percent','cuda_gain_percent'],
                        gain_formula='100 * (B/A - 1)',chosen_gain_criterion_percent=5,reciprocal_B_over_A_threshold=1/1.05,
                        constant_output_allocation_bytes=72*(1<<30),seed_averages_shown=False,
                        confidence_intervals_shown=False,independent_sample_claim=False,
                        measured_dram_bandwidth_claim=False,production_engine_claim=False,
                        cross_study_causal_warp_count_claim=False,
                        recommendations=summary['recommendations'],
                        output_sha256={png.name:sha(png.read_bytes()),svg.name:sha(svg.read_bytes())})
                    sidecar = stage/(NAME+'.json')
                    sidecar.write_text(json.dumps(metadata,indent=2,allow_nan=False)+'\n',encoding='utf-8')
                    checksums = {os.path.relpath(path,destination):sha(source_bytes[name]) for name,path in source_paths.items()}
                    for artifact in (png,svg,sidecar): checksums[artifact.name] = sha(artifact.read_bytes())
                    inventory = stage/'SHA256SUMS'
                    inventory.write_text(''.join(digest+'  '+name+'\n' for name,digest in sorted(checksums.items())),encoding='utf-8')
                    for artifact in (png,svg,sidecar,inventory): os.replace(artifact,destination/artifact.name)
    finally:
        for name,value in previous_cache.items():
            if value is None: os.environ.pop(name,None)
            else: os.environ[name] = value
    print(json.dumps(dict(status='rendered_complete_dataset',directory=str(destination),points_per_panel=18,
                          source_summary_sha256=sha(source_bytes['summary'])),sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=RESULT)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--check-only',action='store_true')
    args = parser.parse_args(argv)
    try:
        render(args.results,args.output_dir,check_only=args.check_only)
        return 0
    except (ValueError,KeyError,TypeError,OSError) as exc:
        print(type(exc).__name__+': '+str(exc),file=__import__('sys').stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
