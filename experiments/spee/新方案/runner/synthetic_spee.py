"""CPU check of whether SPEE can use external levels that instance normalization hides."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

import torch
from torch.nn import functional as F


WORK = Path(__file__).resolve().parents[1]
REPOSITORY = WORK / 'repository'
sys.path.insert(0, str(REPOSITORY))
from models.XLinear import Model


DATA_SEED = 8128
SEEDS = (2025, 2026, 2027)
SPLIT_PAIR_COUNTS = (128, 32, 64)
LOOKBACK = 16
HORIZON = 4
PAIR_BATCH_SIZE = 16
EPOCHS = 120
LEARNING_RATE = .01
SIGNAL_SLOPE = .6
LEVEL_AMPLITUDES = (.5, .75, 1., 1.25)


def fingerprint(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def paired_data():
    generator = torch.Generator().manual_seed(DATA_SEED)
    pair_count = sum(SPLIT_PAIR_COUNTS)
    time = torch.arange(LOOKBACK)
    phase = torch.randint(LOOKBACK, (pair_count, 1), generator=generator)
    external_pattern = torch.tensor([.5, -.5, 1., -1., .25, -.25, .75, -.75] * 2)
    external_shape = external_pattern[(time + phase) % LOOKBACK]
    amplitudes = torch.tensor(LEVEL_AMPLITUDES)[torch.randint(len(LEVEL_AMPLITUDES), (pair_count,), generator=generator)]
    levels = torch.stack((-amplitudes, amplitudes), dim=1)
    location = torch.randint(-4, 5, (pair_count,), generator=generator) * .25
    target_pattern = torch.tensor([-.5, .5, -.25, .25] * 4)
    target_history = (location[:, None] + target_pattern)[:, None, :].expand(-1, 2, -1)
    external_history = external_shape[:, None, :] + levels[:, :, None]
    history = torch.stack((external_history, target_history), dim=-1)

    centered = external_history - external_history.mean(dim=-1, keepdim=True)
    normalized = centered / (centered.var(dim=-1, keepdim=True, unbiased=False) + 1e-5).sqrt()
    torch.testing.assert_close(normalized[:, 0], normalized[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(target_history[:, 0], target_history[:, 1], rtol=0, atol=0)
    torch.testing.assert_close(external_history.mean(dim=-1), levels, rtol=0, atol=0)

    horizon_offset = torch.tensor([-.1, 0., .1, .15])
    placebo = (location[:, None, None] + horizon_offset).expand(-1, 2, -1).unsqueeze(-1)
    positive = placebo + SIGNAL_SLOPE * levels[:, :, None, None]
    return history, levels, {'positive': positive, 'placebo': placebo}


def method_config(method):
    return SimpleNamespace(
        seq_len=LOOKBACK, pred_len=HORIZON, features='MS', enc_in=2,
        d_model=8, c_ff=8, t_ff=12, usenorm=1,
        embed_dropout=0., head_dropout=0., t_dropout=0., c_dropout=0.,
        spee_mode=method,
    )


@torch.no_grad()
def test_metrics(model, history, values, levels):
    model.eval()
    forecasts = model(history.flatten(0, 1)).reshape_as(values)
    residual = forecasts - values
    delta = forecasts[:, 1] - forecasts[:, 0]
    truth_delta = values[:, 1] - values[:, 0]
    level_difference = levels[:, 1] - levels[:, 0]
    return {
        'test_mse': residual.square().mean().item(),
        'test_mae': residual.abs().mean().item(),
        'paired_mean_abs_delta': delta.abs().mean().item(),
        'paired_max_abs_delta': delta.abs().max().item(),
        'paired_delta_rmse': (delta - truth_delta).square().mean().sqrt().item(),
        'estimated_level_slope': ((delta * level_difference[:, None, None]).mean()
                                  / level_difference.square().mean()).item(),
        'true_mean_abs_delta': truth_delta.abs().mean().item(),
    }


def fit(method, seed, history, values, levels, log):
    torch.random.default_generator.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = Model(method_config(method))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    train_x, val_x, test_x = history.split(SPLIT_PAIR_COUNTS)
    train_y, val_y, test_y = values.split(SPLIT_PAIR_COUNTS)
    test_levels = levels.split(SPLIT_PAIR_COUNTS)[-1]
    initial = test_metrics(model, test_x, test_y, test_levels)
    log('initial', **initial)

    best_val_mse = float('inf')
    updates = 0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.
        for batch in torch.randperm(len(train_x), generator=shuffle).split(PAIR_BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(train_x[batch].flatten(0, 1)), train_y[batch].flatten(0, 1))
            loss.backward()
            optimizer.step()
            updates += 1
            total_loss += loss.detach().item() * len(batch)
        model.eval()
        with torch.no_grad():
            val_mse = F.mse_loss(model(val_x.flatten(0, 1)), val_y.flatten(0, 1)).item()
        if val_mse < best_val_mse:
            best_epoch = epoch
            best_val_mse = val_mse
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
        log('epoch', epoch=epoch, updates=updates, train_mse=total_loss / len(train_x), val_mse=val_mse)

    model.load_state_dict(best_state)
    scores = test_metrics(model, test_x, test_y, test_levels)
    result = dict(**scores, best_epoch=best_epoch, best_val_mse=best_val_mse, updates=updates,
                  params=sum(parameter.numel() for parameter in model.parameters()))
    log('result', **result)
    return {**result, **{f'initial_{name}': score for name, score in initial.items()}}


def summarize(rows):
    indexed = {(row['regime'], row['method'], row['seed']): row for row in rows}
    assessments = []
    groups = []
    for regime in ('positive', 'placebo'):
        for method in ('original', 'spee'):
            subset = [indexed[regime, method, seed] for seed in SEEDS]
            metrics = ('test_mse', 'test_mae', 'paired_mean_abs_delta', 'estimated_level_slope')
            groups.append({'regime': regime, 'method': method, **{
                metric: {'mean': statistics.mean(row[metric] for row in subset),
                         'sample_sd': statistics.stdev(row[metric] for row in subset)}
                for metric in metrics
            }})
        for seed in SEEDS:
            original = indexed[regime, 'original', seed]
            spee = indexed[regime, 'spee', seed]
            reduction = 1 - spee['test_mse'] / original['test_mse']
            checks = {
                'both_initial_pair_invariant': max(original['initial_paired_max_abs_delta'],
                                                   spee['initial_paired_max_abs_delta']) <= 1e-6,
                'original_final_pair_invariant': original['paired_max_abs_delta'] <= 1e-6,
            }
            if regime == 'positive':
                checks['spee_test_mse_reduction_at_least_70pct'] = reduction >= .7
                checks['spee_slope_within_0_12_of_truth'] = abs(spee['estimated_level_slope'] - SIGNAL_SLOPE) <= .12
            else:
                checks['spee_placebo_slope_magnitude_at_most_0_03'] = abs(spee['estimated_level_slope']) <= .03
                checks['spee_placebo_mse_increase_at_most_0_005'] = spee['test_mse'] - original['test_mse'] <= .005
            assessments.append({'regime': regime, 'seed': seed, 'spee_test_mse_reduction': reduction,
                                'checks': checks, 'all_pass': all(checks.values())})
    return groups, assessments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=WORK / 'results' / 'mechanism')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    for filename in ('runs.jsonl', 'summary.json', 'summary.csv'):
        if (args.output / filename).exists():
            parser.error('Choose a fresh --output to preserve the existing experiment.')

    history, levels, labels = paired_data()
    revision = subprocess.check_output(['git', '-C', str(REPOSITORY), 'rev-parse', 'HEAD'], text=True).strip()
    metadata = {
        'device': 'cpu', 'threads': 1, 'torch_version': torch.__version__, 'model_revision': revision,
        'data_seed': DATA_SEED, 'seeds': SEEDS, 'split_pairs': dict(zip(('train', 'val', 'test'), SPLIT_PAIR_COUNTS)),
        'lookback': LOOKBACK, 'horizon': HORIZON, 'epochs': EPOCHS, 'optimizer': 'Adam',
        'window_batch_size': PAIR_BATCH_SIZE * 2, 'learning_rate': LEARNING_RATE, 'positive_slope': SIGNAL_SLOPE,
        'level_amplitudes': LEVEL_AMPLITUDES, 'input_sha256': fingerprint(history),
        'target_sha256': {regime: fingerprint(values) for regime, values in labels.items()},
    }

    rows = []
    with (args.output / 'runs.jsonl').open('x', encoding='utf-8') as stream:
        for regime, values in labels.items():
            for seed in SEEDS:
                for method in ('original', 'spee'):
                    run = {'regime': regime, 'seed': seed, 'method': method}

                    def log(event, **fields):
                        print(json.dumps(dict(event=event, **run, **fields), allow_nan=False), file=stream, flush=True)

                    log('start', **metadata, model_config=vars(method_config(method)))
                    row = dict(**run, **fit(method, seed, history, values, levels, log))
                    rows.append(row)
                    print(f'{regime} {seed} {method}: MSE={row["test_mse"]:.8f} '
                          f'MAE={row["test_mae"]:.8f} slope={row["estimated_level_slope"]:.6f}', flush=True)

    groups, assessments = summarize(rows)
    summary = dict(protocol=metadata, group_metrics=groups, checks=assessments,
                   all_checks_pass=all(trial['all_pass'] for trial in assessments))
    with (args.output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        print(file=stream)
    with (args.output / 'summary.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Prespecified mechanism and placebo checks: {summary["all_checks_pass"]}', flush=True)


if __name__ == '__main__':
    main()
