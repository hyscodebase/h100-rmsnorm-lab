"""Final-only row-size figures from the fully audited closed cohort."""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'results/packing-current-c-rows'


def audited_rows():
    snapshot = json.loads((BASE / 'summary.json').read_bytes())
    if (snapshot['dataset_state'] != 'complete' or snapshot['successful_timing_units'] != 18
            or snapshot['observed_admitted_periods'] != 144):
        raise ValueError('Final figures require all 18 closed units / 144 admitted periods')
    sys.path.insert(0, str(ROOT / 'experiments/packing-current-c-rows'))
    import report
    summary, exports = report.build(root=ROOT)
    if (summary['dataset_state'] != 'complete' or summary['successful_timing_units'] != 18
            or summary['observed_admitted_periods'] != 144):
        raise ValueError('Final figures require all 18 closed units / 144 admitted periods')
    for name, raw in exports.items():
        if (BASE / name).read_bytes() != raw:
            raise ValueError('Scientific export differs: ' + name)
    primary = list(csv.DictReader(io.StringIO(exports['primary.csv'].decode())))
    interactions = list(csv.DictReader(io.StringIO(exports['interaction.csv'].decode())))
    expected = {(size, pool, seed) for size in (512, 2048)
                for pool in (1, 64, 1152) for seed in range(8401, 8407)}
    if ({(int(r['rows']), int(r['pool']), int(r['seed'])) for r in primary} != expected
            or len(primary) != 36 or len(interactions) != 18
            or any(r['complete'] != 'True' for r in primary + interactions)):
        raise ValueError('Closed paired figure population differs')
    return summary, primary, interactions


def main():
    summary, primary, interactions = audited_rows()
    # A partial or modified export must fail before plotting imports or writes.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = {1: '#0072B2', 64: '#D55E00', 1152: '#009E73'}
    markers = {1: 'o', 64: 's', 1152: 'D'}
    offsets = {1: -.16, 64: 0, 1152: .16}
    clocks = (('wall', 'Wall clock'), ('cuda', 'CUDA events'))
    destination = BASE / 'figures'
    destination.mkdir(parents=True, exist_ok=True)
    figures = {}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    values = [100 * (float(r[clock + '_ratio_B_over_A']) - 1)
              for r in primary for clock, _ in clocks]
    limits = (min(-6., min(values) - 1.2), max(6., max(values) + 1.2))
    for row_index, size in enumerate((512, 2048)):
        for column, (clock, title) in enumerate(clocks):
            ax = axes[row_index, column]
            for pool in colors:
                selected = [r for r in primary if int(r['rows']) == size and int(r['pool']) == pool]
                ax.scatter([int(r['seed']) - 8400 + offsets[pool] for r in selected],
                           [100 * (float(r[clock + '_ratio_B_over_A']) - 1) for r in selected],
                           color=colors[pool], marker=markers[pool], s=42, label=f'Pool {pool}', zorder=3)
            ax.axhline(0, color='#333333', linewidth=.8)
            # A=qualified current C++, B=original four-physical candidate.
            for threshold in (5.,):
                ax.axhline(threshold, color='#777777', linestyle='--', linewidth=1)
            ax.set(title=f'{size} rows | {title}', ylim=limits, xticks=range(1, 7),
                   xticklabels=range(8401, 8407))
            ax.grid(axis='y', alpha=.2)
    for ax in axes[:, 0]:
        ax.set_ylabel('Four / C++ rate change (%)')
    for ax in axes[-1]:
        ax.set_xlabel('Matched input seed')
    axes[0, 1].legend(frameon=True, facecolor='white', edgecolor='none', framealpha=1., loc='upper right')
    fig.suptitle('Same 72 GiB allocation, paired 512 / 2048 active rows', fontsize=14)
    fig.text(.5, .015, '18 conditions per size. Dashed: +5% for four packing over qualified current C++.\n'
             'Threshold crossing alone is not adoption: all six seeds, both clocks, coverage and correctness gates apply.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .065, 1, .95))
    for suffix in ('png', 'svg'):
        path = destination / ('paired-row-size-ratios.' + suffix)
        fig.savefig(path, **({'dpi': 180} if suffix == 'png' else {}))
        figures[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (clock, title) in zip(axes, clocks):
        for pool in colors:
            selected = [r for r in interactions if int(r['pool']) == pool]
            ax.scatter([int(r['seed']) - 8400 + offsets[pool] for r in selected],
                       [100 * (float(r[clock + '_ratio_small_over_large']) - 1) for r in selected],
                       color=colors[pool], marker=markers[pool], s=42, label=f'Pool {pool}', zorder=3)
        ax.axhline(0, color='#333333', linewidth=.8)
        ax.set(title=title, xlabel='Matched input seed', xticks=range(1, 7), xticklabels=range(8401, 8407))
        ax.grid(axis='y', alpha=.2)
    axes[0].set_ylabel('Change in B/A ratio: 512 vs 2048 rows (%)')
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, loc='upper center', bbox_to_anchor=(.5, .92), ncol=3)
    fig.suptitle('Within-unit descriptive row-size interaction', fontsize=14)
    fig.text(.5, .015, '18 paired conditions per panel; (B/A at 512) / (B/A at 2048) - 1.\n'
             'Rows jointly change grid, reset work and active bytes; no isolated hardware cause or independent-sample CI.',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .08, 1, .82))
    for suffix in ('png', 'svg'):
        path = destination / ('within-unit-row-size-interaction.' + suffix)
        fig.savefig(path, **({'dpi': 180} if suffix == 'png' else {}))
        figures[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    plt.close(fig)
    metadata = dict(scope='Final fully closed paired cohort; descriptive points, no confidence interval or causal/adoption claim',
                    summary_sha256=hashlib.sha256((BASE / 'summary.json').read_bytes()).hexdigest(),
                    plot_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    primary_sha256=hashlib.sha256((BASE / 'primary.csv').read_bytes()).hexdigest(),
                    interaction_sha256=hashlib.sha256((BASE / 'interaction.csv').read_bytes()).hexdigest(),
                    matplotlib_version=matplotlib.__version__, ratio_panels=4, interaction_panels=2,
                    points_per_panel=18, excluded_points=0, images_sha256=figures,
                    recommendation_gates=summary['recommendations'], visual_qa_completed=False)
    (destination / 'FIGURE_MANIFEST.json').write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    print(json.dumps(dict(status='pass', ratio_panels=4, interaction_panels=2, points_per_panel=18)))


if __name__ == '__main__':
    main()
