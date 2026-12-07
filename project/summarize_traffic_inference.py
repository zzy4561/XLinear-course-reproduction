import argparse
import hashlib
import json
import shutil
import statistics
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


METHODS = ('original', 'folded', 'split', 'tiled')
LABELS = ('Original', 'Folded gates', 'Split forecast head', 'Tile 256')
COLORS = ('#596E83', '#418D86', '#30766E', '#744B82')


def describe(values):
    return dict(mean=statistics.mean(values), sample_sd=statistics.stdev(values), min=min(values), max=max(values))


def load_results(run_dir):
    config = json.loads((run_dir / 'protocol.json').read_text(encoding='utf8'))
    if len(set(config['seeds'])) < 3:
        raise ValueError('At least three independent seed records are needed for the course result.')
    trials, logs = {}, {}
    for seed in config['seeds']:
        path = run_dir / f'seed-{seed}.jsonl'
        rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
        epochs = [row for row in rows if row['event'] == 'epoch']
        assert [v['epoch'] for v in epochs] == list(range(1, config['epochs'] + 1))
        assert rows[-1]['event'] == 'paired_result' and rows[-1]['seed'] == seed
        assert rows[-1]['best_epoch'] == min(epochs, key=lambda r: r['val_mse'])['epoch']
        assert all(v['updates'] == v['epoch'] * (config['input_windows']['train'] // config['train_batch'])
                   for v in epochs)
        with (run_dir / f'seed-{seed}.pt').open('rb') as checkpoint:
            checksum = hashlib.file_digest(checkpoint, 'sha256').hexdigest()
        trials[str(seed)] = dict(rows[-1], checkpoint_sha256=checksum)
        logs[str(seed)] = epochs
    assert len({trial['checkpoint_sha256'] for trial in trials.values()}) == len(trials)
    return config, trials, logs


def summary(trials):
    scores = {name: {metric: describe([run['accuracy'][name][metric] for run in trials.values()])
                     for metric in ('mse', 'mae', 'delta_mse', 'delta_mae', 'max_abs_prediction_delta')}
              for name in METHODS}
    timing = {}
    for batch in ('1', '16'):
        timing[batch] = {}
        for name in METHODS:
            timing[batch][name] = {field: describe([v['timing'][batch][name][field] for v in trials.values()])
                                   for field in ('median_ms', 'peak_extra_mib')}
            for field in ('median_ms', 'peak_extra_mib'):
                paired = [100 * (v['timing'][batch][name][field] / v['timing'][batch]['original'][field] - 1)
                          for v in trials.values()]
                timing[batch][name][f'{field}_percent_vs_original'] = describe(paired)
    return scores, timing


def draw_training(logs, output):
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.7), layout='constrained')
    for ax, metric, title in zip(axes, ('train_mse', 'val_mse'), ('Training MSE', 'Validation MSE')):
        for (seed, values), color in zip(logs.items(), COLORS):
            ax.plot([r['epoch'] for r in values], [r[metric] for r in values], label=seed,
                    color=color, marker='o', linewidth=1.8)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_xticks([r['epoch'] for r in next(iter(logs.values()))])
        ax.grid(color='#DEE5E9')
        ax.spines[['top', 'right']].set_visible(False)
    axes[1].legend(frameon=False)
    fig.suptitle('Traffic · original and converted inference share each checkpoint', fontsize=13, fontweight='bold')
    fig.savefig(output, dpi=170, facecolor='white')
    plt.close(fig)


def draw_ablation(timing, output):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.25), layout='constrained')
    positions = np.arange(len(METHODS))
    for ax, field, title, units in zip(axes, ('median_ms', 'peak_extra_mib'),
                                       ('Inference latency', 'Temporary GPU memory'), ('ms / batch', 'MiB')):
        rows = [timing['16'][name][field] for name in METHODS]
        values = [row['mean'] for row in rows]
        errors = [row['sample_sd'] for row in rows]
        ax.barh(positions, values, xerr=errors, color=COLORS, height=0.56, capsize=3)
        ax.set_yticks(positions, LABELS if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel(units)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.grid(axis='x', color='#DEE5E9')
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Traffic 862 sensors · batch 16 · three paired seeds', fontsize=14, fontweight='bold')
    fig.supxlabel('Bars show the mean across checkpoints. Error bars show the sample standard deviation.', fontsize=9)
    fig.savefig(output, dpi=170, facecolor='white')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    protocol, results, training_logs = load_results(args.run_dir)
    if shutil.which('nvidia-smi'):
        protocol['gpu_driver'] = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines()[0]
    accuracy, timing = summary(results)
    args.output.mkdir(parents=True, exist_ok=True)
    payload = dict(protocol=protocol, trials=results, training=training_logs,
                   accuracy_summary=accuracy, timing_summary=timing)
    (args.output / 'traffic-main-innovation-results.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='utf8')
    draw_training(training_logs, args.output / 'traffic-main-training-curves.png')
    draw_ablation(timing, args.output / 'traffic-main-ablation.png')
    for name in METHODS:
        print(name, 'MSE', accuracy[name]['mse'], 'MAE', accuracy[name]['mae'],
              'batch 16', timing['16'][name]['median_ms'], 'MiB', timing['16'][name]['peak_extra_mib'])


if __name__ == '__main__':
    main()
