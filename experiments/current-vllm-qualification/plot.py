"""Plot measured first-pass exactness; no GPU or model-runtime imports."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'results/current-vllm-qualification'


def main():
    summary_path = RESULTS / 'summary.json'
    summary_bytes = summary_path.read_bytes()
    summary = json.loads(summary_bytes)
    if summary['dataset_state'] != 'complete' or summary['observed_units'] != 8:
        raise ValueError('Only the completed eight-unit dataset may be plotted')
    plan = json.loads((Path(__file__).parent / 'plan.json').read_bytes())
    records = [json.loads(p.read_bytes()) for p in sorted((RESULTS / 'units/records').glob('*.json'))]
    records.sort(key=lambda r: (r['rows'], r['seed']))
    values = {name: [] for name in ('normalized_output', 'updated_residual')}
    labels = []
    for record in records:
        labels.append(f"{record['rows']:,} / {record['seed']}")
        fixtures = {case['fixture']: case for case in record['fixtures']}
        for name in values:
            values[name].append([100 * fixtures[f]['passes'][0]['bit_mismatches'][name]
                                 / (record['rows'] * record['width']) for f in plan['fixtures']])
    with tempfile.TemporaryDirectory(prefix='current-qualification-plot-') as cache:
        os.environ['MPLCONFIGDIR'] = cache
        os.environ['XDG_CACHE_HOME'] = cache
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('mismatch', ['#ffffff', '#fee0c2', '#dc6d26'])
        fig, axes = plt.subplots(1, 2, figsize=(15, 7.6), sharey=True)
        fig.subplots_adjust(left=.09, right=.9, bottom=.27, top=.79, wspace=.08)
        image = None
        for axis, (name, matrix) in zip(axes, values.items()):
            image = axis.imshow(matrix, cmap=cmap, vmin=0, vmax=27, aspect='auto')
            axis.set_title('Normalized output' if name == 'normalized_output' else 'Updated residual',
                           fontsize=14, loc='left', pad=15, fontweight='bold')
            axis.set_xticks(range(len(plan['fixtures'])), [f.replace('_', '\n') for f in plan['fixtures']],
                            rotation=45, ha='right', fontsize=9)
            axis.set_yticks(range(len(labels)), labels, fontsize=10)
            axis.tick_params(length=0, pad=8)
            for i, row in enumerate(matrix):
                for j, value in enumerate(row):
                    axis.text(j, i, f'{value:.1f}', ha='center', va='center', fontsize=9,
                              color='#3d2922' if value else '#777777')
            for spine in axis.spines.values():
                spine.set_color('#dddddd')
        axes[0].set_ylabel('Rows / seed', fontsize=11, labelpad=12)
        colorbar_axis = fig.add_axes([.925, .3, .012, .45])
        fig.colorbar(image, cax=colorbar_axis, label='Mismatched elements (%)')
        fig.text(.09, .93, 'Current C-operator exactness: unchanged candidate rejected in 8/8 units',
                 fontsize=18, fontweight='bold', color='#1f2933')
        fig.text(.09, .875, 'vLLM 0.34.0 C operator | Torch 2.14.0+cu126 | CUDA 12.9 compiler | H100 80GB',
                 fontsize=11, color='#58616a')
        fig.text(.09, .085, 'First pass only: all elements in each fixture. The same-input recheck reproduced every output hash.\n'
                 '64 fixture comparisons; updated residuals all exact. No current-version timing or performance result.',
                 fontsize=10, color='#58616a', linespacing=1.6)
        out = RESULTS / 'figures'
        out.mkdir(exist_ok=True)
        png = out / 'current-c-exactness.png'
        fig.savefig(png, dpi=160, facecolor='white')
        plt.close(fig)
    metadata = {'summary_sha256': hashlib.sha256(summary_bytes).hexdigest(),
                'plot_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'figure_sha256': hashlib.sha256(png.read_bytes()).hexdigest(),
                'scope': 'First-pass per-element mismatch percentages, eight shapes/seeds; matched rechecks are not independent samples; no timing',
                'fixtures': plan['fixtures'], 'rows_and_seed': labels,
                'values_percent': values}
    (out / 'current-c-exactness.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'figure': str(png), 'summary_sha256': metadata['summary_sha256']}))


if __name__ == '__main__':
    main()
