from collections import defaultdict
from csv import DictReader
import json
from pathlib import Path
from statistics import mean, pstdev, stdev

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


ROOT = Path(__file__).resolve().parent
DATASETS = ('ETTh1', 'ETTh2')
METHODS = ('original', 'tied', 'narrow')
SEEDS = (2025, 2026, 2027)
METRICS = ('mse', 'mae')


def statistics(values):
    return dict(mean=mean(values), sample_sd=stdev(values), min=min(values), max=max(values))


def load_run(dataset, method, seed):
    filename = f'{dataset}-{method}-{seed}-cuda.jsonl'
    records = [json.loads(line) for line in (ROOT / 'xlinear-daily-runs' / filename).read_text().splitlines()]
    assert [row['epoch'] for row in records[:-1]] == list(range(1, 31))
    assert all((row['dataset'], row['method'], row['seed'], row['device'], row['cuda_graph'])
               == (dataset, method, seed, 'cuda', True) for row in records)
    result = records[-1]
    assert result['updates'] == 7920 and result['test_windows'] == 2784
    assert result['best_epoch'] == min(records[:-1], key=lambda row: (row['val_mse'], -row['epoch']))['epoch']
    for metric in METRICS:
        days = result[f'test_{metric}_by_day']
        assert len(days) == 4 and abs(mean(days) - result[f'test_{metric}']) < 1e-7
    return result


def as_oil_temperature(result, ot_std):
    return {
        metric: {'overall': result[f'test_{metric}'] * factor,
                 'days': [v * factor for v in result[f'test_{metric}_by_day']]}
        for metric, factor in [('mse', ot_std**2), ('mae', ot_std)]
    }


def render(paired_percent, output):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey='row', layout='constrained')
    days = np.arange(1, 5)
    styles = {'tied': ('#14736D', 'o', -0.12, 'Tied gate'),
              'narrow': ('#A94D19', 's', 0.12, 'Narrow gate')}
    for i, metric in enumerate(METRICS):
        for j, dataset in enumerate(DATASETS):
            ax = axes[i, j]
            ax.axhline(0, color='#677488', ls='--', lw=1, zorder=0)
            ax.grid(axis='y', color='#E3E8EC', lw=0.8)
            for method, (color, marker, offset, label) in styles.items():
                values = np.asarray(paired_percent[dataset][method][metric])[:, 1:]
                for k, points in enumerate(values):
                    ax.scatter(days + offset + (k - 1) * 0.05, points, s=23,
                               marker=marker, color=color, alpha=0.42, zorder=2)
                ax.plot(days + offset, values.mean(axis=0), lw=2, marker=marker,
                        ms=5.5, color=color, label=label, zorder=3)
            ax.set_xticks(days)
            ax.set_xlim(0.65, 4.35)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
            ax.spines[['top', 'right']].set_visible(False)
            if i == 0:
                ax.set_title(dataset, loc='left', fontweight='bold')
            else:
                ax.set_xlabel('Forecast day')
            if j == 0:
                ax.set_ylabel(f'{metric.upper()} change vs. original')
    axes[0, 1].legend(frameon=False, loc='best')
    fig.suptitle('Forecast error after temporal-gate compression', x=0.01, ha='left',
                 fontsize=16, fontweight='bold')
    fig.supxlabel('Faint points show individual paired seeds (2025–2027). Lines show their mean. Lower is better.',
                 color='#455364', fontsize=9)
    fig.savefig(output, dpi=180, facecolor='white')
    plt.close(fig)


def main():
    output = ROOT.parent / 'outputs'
    report = {
        'protocol': dict(seeds=SEEDS, epochs=30, updates=7920, test_windows=2784,
                         history_hours=96, prediction_hours=96, day_hours=24,
                         metrics='MSE and MAE are standardized unless marked as original oil-temperature scale.',
                         environment='RTX 4060 Laptop, PyTorch 2.11.0+cu128, CUDA Graph and fused Adam'),
        'datasets': {},
    }
    paired_percent = defaultdict(dict)
    for dataset in DATASETS:
        with (ROOT / 'XLinear-course-reproduction' / 'dataset' / f'{dataset}.csv').open() as file:
            ot_std = pstdev(float(row['OT']) for _, row in zip(range(8640), DictReader(file)))
        runs = {method: [load_run(dataset, method, seed) for seed in SEEDS] for method in METHODS}
        per_method = {}
        for method, trials in runs.items():
            params = {run['params'] for run in trials}
            assert len(params) == 1
            method_report = dict(params=params.pop(), runs=[])
            per_method[method] = method_report
            for run in trials:
                brief = {field: run[field] for field in ('seed', 'best_epoch', 'test_mse', 'test_mae',
                                                          'test_mse_by_day', 'test_mae_by_day')}
                brief['original_oil_temperature_scale'] = as_oil_temperature(run, ot_std)
                method_report['runs'].append(brief)
            method_report['overall'] = {metric: statistics([r[f'test_{metric}'] for r in trials])
                                        for metric in METRICS}
            method_report['by_day'] = {
                metric: [statistics([r[f'test_{metric}_by_day'][day] for r in trials]) for day in range(4)]
                for metric in METRICS
            }
            print(dataset, method, json.dumps(method_report['overall']),
                  'daily MAE (original scale)', [round(r['mean'] * ot_std, 5) for r in method_report['by_day']['mae']])
            method_report['paired_vs_original'] = {}
            paired_percent[dataset][method] = {}
            for metric in METRICS:
                rows = [(r[f'test_{metric}'], *r[f'test_{metric}_by_day']) for r in trials]
                original = [(r[f'test_{metric}'], *r[f'test_{metric}_by_day']) for r in runs['original']]
                differences = [[a - b for a, b in zip(trial, base)] for trial, base in zip(rows, original)]
                percentages = [[100 * delta / b for delta, b in zip(pair, base)]
                               for pair, base in zip(differences, original)]
                paired_percent[dataset][method][metric] = percentages
                method_report['paired_vs_original'][metric] = {
                    'columns': ['overall', 'day1', 'day2', 'day3', 'day4'],
                    'absolute_by_seed': differences,
                    'percent_by_seed': percentages,
                    'absolute_summary': [statistics(column) for column in zip(*differences)],
                    'percent_summary': [statistics(column) for column in zip(*percentages)],
                }
                if method != 'original':
                    print('paired', dataset, method, metric, np.round(percentages, 4).tolist())
            old_file = output / 'controlled' / f'{dataset}-{method}-2025-cuda.jsonl'
            old = json.loads(old_file.read_text().splitlines()[-1])
            method_report['delta_from_prior_2025_run'] = {metric: trials[0][f'test_{metric}'] - old[f'test_{metric}']
                                                         for metric in METRICS}
        report['datasets'][dataset] = dict(train_ot_std=ot_std, methods=per_method)

    (output / 'xlinear-three-seed-results.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    render(paired_percent, output / 'xlinear-paired-error-by-day.png')


if __name__ == '__main__':
    main()
