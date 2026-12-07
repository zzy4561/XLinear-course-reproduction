import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


WORK = Path(__file__).resolve().parent
OUT = WORK.parent / 'outputs'


def render(report):
    stats = report['old_vs_new']['2048']['timings_fp32']['16']
    stages = ('original', 'prior_commuted', 'temporal_fold', 'fold_split', 'tile512', 'tile256')
    names = ('Original', 'Prior rewrite', 'Fold time gate', 'Split forecast head', 'Tile 512', 'Tile 256')
    colors = ('#53677D', '#72869A', '#398F89', '#268075', '#8E6A95', '#714476')
    positions = np.arange(len(stages))
    fig, (latency, memory) = plt.subplots(1, 2, figsize=(10.6, 4.45), layout='constrained')
    for ax, key, title, unit in (
        (latency, 'median_ms', 'Inference latency', 'ms / batch'),
        (memory, 'peak_extra_mib', 'Temporary GPU memory', 'MiB'),
    ):
        values = [stats[stage][key] for stage in stages]
        ax.barh(positions, values, height=0.53, color=colors, zorder=2)
        ax.set_yticks(positions, names if ax is latency else [])
        ax.invert_yaxis()
        ax.grid(axis='x', color='#DCE2E8', zorder=0)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
        ax.set_xlim(0, max(values) * 1.17)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_xlabel(unit)
        for index, value in enumerate(values):
            label = f'{value:.2f}' if ax is latency else f'{value:,.0f}'
            ax.text(value + max(values) * 0.025, index, label, va='center', fontsize=9)
    fig.suptitle('Exact XLinear inference rewrites', x=0.015, ha='left', fontweight='bold', fontsize=16)
    fig.supxlabel('Traffic inputs · 2,048 features · batch 16 · FP32, TF32 disabled · RTX 4060 Laptop', fontsize=9)
    fig.savefig(OUT / 'xlinear-equivalent-folding-benchmark.png', dpi=180, facecolor='white')
    plt.close(fig)


def main():
    first = json.loads((WORK / 'traffic-folded-benchmark-v2.json').read_text(encoding='utf8'))
    repeat = json.loads((WORK / 'traffic-folded-benchmark-v3.json').read_text(encoding='utf8'))
    for report in (first, repeat):
        assert report['test_windows'] == 3413 and report['repeats'] == 41
        assert 'tile256' in report['old_vs_new']['2048']['timings_fp32']['16']
        assert set(report['old_vs_new']) == {'128', '2048'}
    trained = repeat['old_vs_new']['128']['full_test_fp32']
    assert 'tile32' in trained
    assert abs(trained['tile32']['mse'] - trained['original']['mse']) < 1e-6
    assert abs(trained['tile32']['mae'] - trained['original']['mae']) < 1e-6
    final = OUT / 'xlinear-equivalent-folding-results.json'
    final.write_text(json.dumps({
        'primary': repeat, 'independent_timing_repeat': first,
        'timing_method': 'Synchronized wall-clock target inference; five warmups per method, 41 interleaved samples. Peak extra allocated memory excludes loaded weights. FP32 and TF32 timed separately.',
        'correctness': 'Real-arithmetic equivalence for eval mode; changes to floating-point rounding are measured. No retraining. 128-wide checkpoint verified on all 3413 test windows; full width initialized, for paper-shape profiling.',
        'dataset_sha256': 'cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16',
    }, indent=2) + '\n', encoding='utf8')
    render(repeat)
    archive_path = OUT / 'xlinear-equivalent-inference.zip'
    with ZipFile(archive_path, 'w', compression=ZIP_DEFLATED) as archive:
        for filename in ('fold_xlinear_inference.py', 'benchmark_folded_xlinear.py',
                         'traffic_adaptive_routing.py', 'traffic_gate_pilot.py'):
            archive.write(WORK / filename, filename)
        archive.write(WORK / 'traffic-routing-runs' / 'dense-2027.pt', 'dense-2027.pt')
        archive.write(final, final.name)
        archive.writestr('usage.txt', r'''Requires PyTorch. The folding module itself depends only on PyTorch.

from fold_xlinear_inference import FoldedXLinear, TiledFoldedXLinear
model.eval()  # Load the original multivariate XLinear checkpoint before freezing.
single = FoldedXLinear(model, 'fold_split_matmul')
batched = TiledFoldedXLinear(model, tile_width=256)
with torch.inference_mode():
    forecast = batched(batch)

Both wrappers snapshot the loaded checkpoint. Rebuild the wrapper when weights change.
They support the original multivariate XLinear inference path with dropout disabled.
Batch and tile sizes above are choices measured for the full Traffic model on RTX 4060 Laptop.

Benchmark dependencies: CUDA-enabled PyTorch, pandas, NumPy.
python benchmark_folded_xlinear.py --repo REPO --data traffic.csv --checkpoint dense-2027.pt --output benchmark.json

Traffic CSV: https://huggingface.co/datasets/thuml/Time-Series-Library/blob/main/traffic/traffic.csv
Dataset SHA256: cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16
Use XLinear course checkout commit 4a8c5cb. The repository and dataset are separate.
The included 128-feature checkpoint was fitted on Traffic using seed 2027 in the prior pilot.
''')
    with ZipFile(archive_path) as archive:
        assert archive.testzip() is None
    for name, m in trained.items():
        print(name, m['mse'], m['mae'], m['max_abs_output_delta'])
    for report in (first, repeat):
        for batch, mode in [('1', 'fold_split_matmul'), ('16', 'tile256')]:
            source = report['old_vs_new']['2048']['timings_fp32'][batch]
            print(batch, {name: (v['median_ms'], v['peak_extra_mib']) for name, v in source.items()
                          if name in ('original', 'prior_commuted', mode)})


if __name__ == '__main__':
    main()
