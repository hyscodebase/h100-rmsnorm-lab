"""Compare first-pass exactness on authenticated repeated and fresh inputs."""
import hashlib
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/current-vllm-rounding-ablation'


def main():
    old_path = ROOT / 'results/current-vllm-qualification/summary.json'
    new_path = OUT / 'summary.json'
    old = json.loads(old_path.read_bytes())
    new = json.loads(new_path.read_bytes())
    if not new['qualification_passed'] or not new['matched_predecessor']['all_matched']:
        raise ValueError('The paired figure requires complete exactness and authenticated matching')
    fixtures = json.loads(Path(__file__).with_name('plan.json').read_bytes())['fixtures']
    prior = [json.loads(p.read_bytes()) for p in (old_path.parent / 'units/records').glob('*.json')]
    current = [json.loads(p.read_bytes()) for p in (OUT / 'units/records').glob('*.json')]
    groups = [prior, [r for r in current if r['seed'] in (6500, 6501)],
              [r for r in current if r['seed'] in (6700, 6701)]]
    values = []
    for records in groups:
        if len(records) != 8:
            raise ValueError('Each displayed cohort must contain eight units')
        column = []
        for fixture in fixtures:
            mismatch = sum(next(c for c in r['fixtures'] if c['fixture'] == fixture)['passes'][0]
                           ['bit_mismatches']['normalized_output'] for r in records)
            elements = sum(r['rows'] * r['width'] for r in records)
            column.append(100 * mismatch / elements)
        values.append(column)
    matrix = [list(row) for row in zip(*values)]
    with tempfile.TemporaryDirectory(prefix='rounding-ablation-plot-') as cache:
        os.environ['MPLCONFIGDIR'] = os.environ['XDG_CACHE_HOME'] = cache
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        fig, ax = plt.subplots(figsize=(12, 7.5))
        fig.subplots_adjust(left=.25, right=.86, bottom=.21, top=.73)
        cmap = LinearSegmentedColormap.from_list('mismatch', ['#ffffff', '#fee0c2', '#dc6d26'])
        im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=27, aspect='auto')
        ax.set_xticks([0, 1, 2], ['Original candidate\nRepeated inputs', 'Final-round candidate\nRepeated inputs',
                                 'Final-round candidate\nFresh inputs'], fontsize=11)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(fixtures)), [f.replace('_', ' ') for f in fixtures], fontsize=10)
        ax.tick_params(length=0, pad=12)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                ax.text(j, i, f'{value:.2f}%', ha='center', va='center', fontsize=12,
                        color='#6c2f10' if value else '#246044')
        for spine in ax.spines.values():
            spine.set_color('#dddddd')
        fig.colorbar(im, ax=ax, fraction=.045, pad=.04, label='Normalized-output mismatch (%)')
        fig.text(.1, .94, 'Single-final-round candidate: exact on repeated and fresh fixtures',
                 fontsize=17, fontweight='bold', color='#1f2933')
        fig.text(.1, .885, 'Same vLLM 0.34.0 C binary | H100 | BF16 | four row counts | eight units per column',
                 fontsize=10.5, color='#58616a')
        fig.text(.1, .11, 'Pooled first-pass element percentages. All repeated-input and reference-output hashes match.\n'
                 'Updated residuals are exact in every group. Rechecks are not independent samples. No timing result.',
                 fontsize=10, color='#58616a', linespacing=1.7)
        folder = OUT / 'figures'
        folder.mkdir(exist_ok=True)
        png = folder / 'rounding-ablation.png'
        fig.savefig(png, dpi=160, facecolor='white')
        plt.close(fig)
    metadata = {'prior_summary_sha256': hashlib.sha256(old_path.read_bytes()).hexdigest(),
                'ablation_summary_sha256': hashlib.sha256(new_path.read_bytes()).hexdigest(),
                'plot_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'figure_sha256': hashlib.sha256(png.read_bytes()).hexdigest(),
                'fixtures': fixtures, 'normalized_output_element_percentages': matrix,
                'column_units': [8, 8, 8],
                'scope': 'Pooled first-pass element percentages; updated residual exact; no timing or sole-cause claim'}
    (folder / 'rounding-ablation.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(json.dumps({'figure': str(png), 'summary_sha256': metadata['ablation_summary_sha256']}))


if __name__ == '__main__':
    main()
