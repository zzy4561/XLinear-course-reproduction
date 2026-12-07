import json
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


WORK = Path(__file__).resolve().parent
OUTPUTS = WORK.parent / 'outputs'
NEW = WORK / 'traffic-routing-runs'
SEEDS = (2025, 2026, 2027)
METHODS = ('dense', 'pooled', 'static', 'adaptive')
LABELS = {'dense': 'Dense', 'pruned': 'Exact pruning', 'commuted': 'Exact rewrite',
          'pooled': 'Grouped summary', 'static': 'Static shortlist', 'adaptive': 'Adaptive shortlist'}
COLORS = {'dense': '#43556c', 'pruned': '#72869f', 'commuted': '#344b9e',
          'pooled': '#9c6219', 'static': '#23877f', 'adaptive': '#783674'}


def load(method, seed):
    folder = NEW
    if seed != 2027 and method == 'dense':
        folder = WORK / 'traffic-gate-pilot'
    if seed != 2027 and method == 'pooled':
        folder = WORK / 'traffic-gate-pooled'
    path = folder / f'{method}-{seed}.jsonl'
    rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
    assert [row['epoch'] for row in rows[:-1]] == list(range(1, 9))
    last = rows[-1]
    assert (last['method'], last['seed'], last['epochs'], last['updates']) == (method, seed, 8, 6040)
    assert last['best_epoch'] == min(rows[:-1], key=lambda r: r['val_mse'])['epoch']
    return path, last


def macs(width):
    c, t, h = 862, 96, 64
    return dict(dense=4*c*h*width, pruned=3*c*h*width,
                commuted=c*h*t+h*t*width+2*c*h*width)


def chart(trials, profiles):
    fig, (accuracy, runtime) = plt.subplots(1, 2, figsize=(11, 4.4), layout='constrained')
    for i, method in enumerate(METHODS):
        values = [r['test_mse'] for r in trials[method]['runs']]
        accuracy.scatter(values, np.arange(3) * 0.07 + i - 0.07, s=45, color=COLORS[method], alpha=0.55)
        accuracy.scatter(mean(values), i, s=115, color=COLORS[method], edgecolor='white', linewidth=1.2)
    accuracy.set_title('Forecast accuracy · 128 features', loc='left', fontweight='bold')
    accuracy.set_yticks(range(len(METHODS)), [LABELS[m] for m in METHODS])
    accuracy.invert_yaxis()
    accuracy.set_xlabel('Test MSE (three paired seeds)')
    accuracy.grid(axis='x', alpha=0.25)

    shown = ('dense', 'pruned', 'commuted', 'pooled', 'static', 'adaptive')
    for i, method in enumerate(shown):
        data = profiles['2048']['16'][method]
        pos = data['median_ms']
        runtime.errorbar(pos, i, xerr=[[pos - data['p25_ms']], [data['p75_ms'] - pos]],
                         fmt='o', markersize=8, capsize=3, color=COLORS[method])
    runtime.set_title('Batched inference · 2,048 features', loc='left', fontweight='bold')
    runtime.set_yticks(range(len(shown)), [LABELS[m] for m in shown])
    runtime.invert_yaxis()
    runtime.set_xlabel('Milliseconds per batch of 16 (median and IQR)')
    runtime.grid(axis='x', alpha=0.25)
    for ax in (accuracy, runtime):
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Traffic: supervised sensor selection and exact gate rewrites', x=0.01, ha='left',
                 fontsize=15, fontweight='bold')
    fig.savefig(OUTPUTS / 'traffic-adaptive-routing-comparison.png', dpi=170, facecolor='white')
    plt.close(fig)


def main():
    profiles = json.loads((NEW / 'profile.json').read_text(encoding='utf8'))
    assert all(p['commuted_max_abs_fp32_delta'] < 3e-6 for p in profiles.values())
    trials, raw_paths = {}, []
    for method in METHODS:
        runs = []
        for seed in SEEDS:
            path, row = load(method, seed)
            raw_paths.append(path)
            runs.append(row)
        metrics = ('test_mse', 'test_mae', 'val_mse', 'seconds')
        trials[method] = dict(runs=runs, metric_mean={k: mean(r[k] for r in runs) for k in metrics},
                              metric_sample_sd={k: stdev(r[k] for r in runs) for k in metrics})
        if method == 'adaptive':
            assert all(0 <= r['fraction_matching_static'] <= 1 for r in runs)
    pairs = {}
    for method, baseline in (('static', 'pooled'), ('adaptive', 'static'), ('adaptive', 'dense')):
        key = f'{method}_vs_{baseline}'
        pairs[key] = {metric: [100 * (a[metric] / b[metric] - 1) for a, b in
                               zip(trials[method]['runs'], trials[baseline]['runs'])] for metric in ('test_mse', 'test_mae')}
    report = dict(protocol=dict(dataset='Traffic, TSLib (862 sensors, 17544 rows)', seeds=SEEDS,
                                history_steps=96, forecast_steps=96, epochs=8, batch_size=16,
                                train_windows=12089, validation_windows=1661, test_windows=3413,
                                configured_model_dim=128, training_anchor='Fixed budget, validation MSE checkpoint',
                                n_candidates=24, active_neighbors=4, route_width=8,
                                candidates='Maximum absolute innovation correlations across lags 1, 3 and 6, fitted on training rows only.',
                                optimizer='Same CUDA-graph training loop as prior Traffic pilot',
                                controls='Reused 2025/2026 dense and pooled controls and reran both for 2027.'),
                  trials=trials, paired_percent_changes=pairs, profile=profiles,
                  profile_notes='RTX 4060 Laptop, 41 synchronized samples per model, interleaved on real validation windows. The 128-wide exact comparisons use the trained 2027 dense checkpoint when present. Other shapes use initialized weights. TF32 allowed for timing, FP32 equivalence checks.',
                  exact_variable_gate_macs_per_window={str(w): macs(w) for w in (128, 2048)})
    path = OUTPUTS / 'traffic-adaptive-routing-results.json'
    path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    chart(trials, profiles)
    with ZipFile(OUTPUTS / 'traffic-adaptive-routing-reproduction.zip', 'w', compression=ZIP_DEFLATED) as archive:
        for script in ('traffic_adaptive_routing.py', 'traffic_gate_pilot.py'):
            archive.write(WORK / script, script)
        for item in raw_paths:
            archive.write(item, f'runs/{item.name}')
        archive.write(path, path.name)
        archive.writestr('usage.txt', 'Requires CUDA-enabled PyTorch, pandas, NumPy, and the XLinear course checkout.\n'
                         'Use Traffic CSV from https://huggingface.co/datasets/thuml/Time-Series-Library/blob/main/traffic/traffic.csv\n'
                         'SHA256: cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16\n\n'
                         'python traffic_adaptive_routing.py --repo REPO --data traffic.csv --output runs --methods dense pooled static adaptive\n'
                         'python traffic_adaptive_routing.py --repo REPO --data traffic.csv --output runs --profile\n')
    for k, v in trials.items():
        print(k, v['metric_mean'], v['metric_sample_sd'])
        if k == 'adaptive':
            print('probe', [{key: r[key] for key in ('seed', 'fraction_matching_static', 'force_static_test_mse',
                                                      'soft_all_test_mse', 'test_mse')} for r in v['runs']])
    print('paired percent changes:', pairs)
    print('profile:', {d: {b: {m: (round(v['median_ms'], 3), round(v['peak_extra_mib'], 2))
                             for m, v in settings.items() if isinstance(v, dict)} for b,settings in p.items() if isinstance(settings,dict)}
                       for d,p in profiles.items()})


if __name__ == '__main__':
    main()
