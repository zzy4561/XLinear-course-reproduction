import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np


WORK = Path(__file__).resolve().parent
OUTPUT = WORK.parent / 'outputs'
HORIZONS = (96, 336)
METHODS = ('original', 'tied', 'narrow')
SEEDS = (2025, 2026, 2027)
METRICS = ('mse', 'mae')
EXPECTED_BUDGETS = {96: (20, 22920, 10432), 336: (30, 34170, 10204 // 32 * 32)}


def stat(values):
    return dict(mean=mean(values), sample_sd=stdev(values), min=min(values), max=max(values))


def read_run(horizon, method, seed):
    path = WORK / 'weather-gate-runs' / f'weather-{horizon}-{method}-{seed}.jsonl'
    rows = [json.loads(value) for value in path.read_text(encoding='utf8').splitlines()]
    epochs, updates, windows = EXPECTED_BUDGETS[horizon]
    result = rows[-1]
    assert [row['epoch'] for row in rows[:-1]] == list(range(1, epochs + 1))
    assert all((row['horizon'], row['method'], row['seed'], row['cuda_graph']) == (horizon, method, seed, True)
               for row in rows)
    assert result['best_epoch'] == min(rows[:-1], key=lambda row: (row['val_mse'], -row['epoch']))['epoch']
    assert (result['epochs'], result['updates'], result['test_windows']) == (epochs, updates, windows), result
    return result


def summarize(trials, baseline):
    variants = [(r['test_mse'], r['test_mae']) for r in trials]
    originals = [(r['test_mse'], r['test_mae']) for r in baseline]
    report = {}
    for i, metric in enumerate(METRICS):
        absolute = [a[i] - b[i] for a, b in zip(variants, originals)]
        percentages = [100 * delta / b[i] for delta, b in zip(absolute, originals)]
        report[metric] = dict(absolute_by_seed=absolute, absolute=stat(absolute),
                              percent_by_seed=percentages, percent=stat(percentages))
    return report


def simple_baselines(ot, horizon, windows):
    target_scale = ot[:36887].std()
    forecast_windows = np.lib.stride_tricks.sliding_window_view(ot[-10539 - 96:], 96 + horizon)[:windows]
    history, actual = forecast_windows[:, :96], forecast_windows[:, 96:]
    estimates = {'last_observation': history[:, -1:], 'historical_window_mean': history.mean(axis=1, keepdims=True)}
    return {method: {'mse': float(np.mean(((actual - estimate) / target_scale)**2)),
                     'mae_ppm': float(np.mean(np.abs(actual - estimate)))}
            for method, estimate in estimates.items()}


def render(report):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.35), layout='constrained')
    styles = {'tied': ('#14736D', 'o', -0.14, 'Tied gate'), 'narrow': ('#A94D19', 's', 0.14, 'Narrow gate')}
    for metric, ax in zip(METRICS, axes):
        ax.set_title(f'{metric.upper()} change vs. original', loc='left', fontweight='bold')
        ax.axhline(0, color='#677488', lw=1, ls='--')
        ax.grid(axis='y', color='#E2E8EB')
        for col, horizon in enumerate(HORIZONS):
            for method, (color, marker, offset, _) in styles.items():
                values = report['horizons'][horizon][method]['paired_vs_original'][metric]['percent_by_seed']
                x = col + offset
                ax.scatter([x - 0.04, x, x + 0.04], values, color=color, marker=marker, s=32, alpha=0.45, zorder=3)
                ax.scatter([x], [mean(values)], color=color, marker=marker, edgecolor='white', lw=0.9, s=96, zorder=4)
        ax.set_xticks([0, 1], ['96 steps (16 h)', '336 steps (56 h)'])
        ax.set_xlim(-0.45, 1.45)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100))
        ax.spines[['right', 'top']].set_visible(False)
    handles = [Line2D([0], [0], marker=marker, color=color, linestyle='none', label=label, markersize=7)
               for color, marker, _, label in styles.values()]
    fig.legend(handles=handles, loc='outside upper right', frameon=False, ncols=2)
    fig.suptitle('Weather: temporal-gate compression', x=0.01, ha='left', fontsize=15, fontweight='bold')
    fig.supxlabel('Small markers: paired seeds 2025–2027. Large markers: mean. Lower is better.', fontsize=9)
    fig.savefig(OUTPUT / 'xlinear-weather-gate-comparison.png', dpi=170, facecolor='white')
    plt.close(fig)


def main():
    data_path = WORK / 'weather.csv'
    with data_path.open(encoding='utf8') as data_file:
        ot = np.asarray([float(row['OT']) for row in csv.DictReader(data_file)])
    report = {'dataset': 'Weather (TSLib / Autoformer)', 'target': 'OT (CO2, ppm)',
              'data_source': 'https://huggingface.co/datasets/thuml/Time-Series-Library/blob/main/weather/weather.csv',
              'input_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
              'seeds': SEEDS, 'history_steps': 96, 'minutes_per_step': 10,
              'split_counts': [36887, 5270, 10539], 'training_target_sentinel_minus_9999': 50,
              'metric_scale': 'MSE and MAE standardized by the training-only scaler; mae_ppm in source units.',
              'comparison': 'Identical batches, epochs, and validation checkpoint criterion within horizon. '
                            'Weather settings use the author recipe per horizon, with the course controlled loop.',
              'environment': 'RTX 4060 Laptop, CUDA Graph, fused Adam, PyTorch 2.11.0+cu128',
              'horizons': {}, 'reference_baselines': {}}
    for horizon in HORIZONS:
        results = {method: [read_run(horizon, method, seed) for seed in SEEDS] for method in METHODS}
        report['reference_baselines'][horizon] = simple_baselines(ot, horizon, results['original'][0]['test_windows'])
        budget = report['horizons'][horizon] = {}
        for method, runs in results.items():
            assert len({r['params'] for r in runs}) == 1
            overall = {metric: stat([r[f'test_{metric}'] for r in runs]) for metric in METRICS}
            item = budget[method] = dict(runs=runs, params=runs[0]['params'], **overall,
                                         mae_ppm=stat([r['test_mae'] * r['ot_training_std'] for r in runs]))
            item['paired_vs_original'] = summarize(runs, results['original'])
            item['paired_vs_tied'] = summarize(runs, results['tied'])
            print(horizon, method, item['params'], 'mse', item['mse'], 'mae', item['mae'], 'ppm', item['mae_ppm'])
            if method != 'original':
                for metric in METRICS:
                    print(metric, 'vs original', item['paired_vs_original'][metric]['percent_by_seed'],
                          'vs tied', item['paired_vs_tied'][metric]['percent_by_seed'])
    (OUTPUT / 'xlinear-weather-gate-results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    render(report)


if __name__ == '__main__':
    main()
