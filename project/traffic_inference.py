"""Paired Traffic inference benchmark on independently trained XLinear checkpoints."""

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from fold_xlinear_inference import FoldedXLinear, TiledFoldedXLinear


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_provider.data_loader import Dataset_Custom
from models import XLinear


TRAFFIC_SHA256 = 'cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16'
CHANNELS, HISTORY, HORIZON = 862, 96, 96
WIDTH, TEMPORAL_WIDTH, BATCH = 2048, 400, 16


def read_splits(path):
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != TRAFFIC_SHA256:
        raise ValueError(f'Traffic dataset SHA-256 differs from the benchmark: {actual}')
    splits = {}
    for flag in ('train', 'val', 'test'):
        ds = Dataset_Custom(path.parent, flag=flag, size=[HISTORY, 48, HORIZON], features='M',
                            data_path=path.name, timeenc=1, freq='h')
        values = torch.as_tensor(ds.data_x, device='cuda', dtype=torch.float32)
        assert torch.isfinite(values).all() and values.shape[1] == CHANNELS
        windows = values.unfold(0, HISTORY + HORIZON, 1).transpose(1, 2)
        assert len(windows) == len(ds)
        splits[flag] = windows[:, :HISTORY], windows[:, HISTORY:]
    return splits


def make_model(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = SimpleNamespace(seq_len=HISTORY, pred_len=HORIZON, d_model=WIDTH, enc_in=CHANNELS,
                          c_ff=64, t_ff=TEMPORAL_WIDTH, usenorm=1, embed_dropout=0.1,
                          head_dropout=0.7, t_dropout=0.1, c_dropout=0.1, features='M')
    return XLinear.Model(cfg).cuda()


@torch.inference_mode()
def validation(model, split):
    model.eval()
    inputs, targets = split
    total = torch.zeros(2, device='cuda', dtype=torch.float64)
    for x, y in zip(inputs.split(BATCH), targets.split(BATCH)):
        error = model(x.contiguous()) - y
        total[0] += error.square().sum(dtype=torch.float64)
        total[1] += error.abs().sum(dtype=torch.float64)
    return (total / targets.numel()).tolist()


def train_model(model, splits, seed, epochs, path, log):
    torch.backends.cuda.matmul.allow_tf32 = True
    x, y = splits['train']
    num_batches = len(x) // BATCH
    opt = torch.optim.Adam(model.parameters(), lr=torch.tensor(1e-4, device='cuda'), fused=True, capturable=True)
    stream = torch.cuda.Stream()
    rng = torch.Generator(device='cuda').manual_seed(seed)
    graph = None
    best = float('inf')
    started = time.perf_counter()

    def step(features, labels):
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
            loss = F.mse_loss(model(features), labels)
        loss.backward()
        opt.step()
        return loss.detach()

    for epoch in range(1, epochs + 1):
        model.train()
        indices = torch.randperm(len(x), generator=rng, device='cuda')[:num_batches * BATCH]
        batches = indices.split(BATCH)
        losses = []
        if graph is None:
            default = torch.cuda.current_stream()
            stream.wait_stream(default)
            with torch.cuda.stream(stream):
                for batch in batches[:3]:
                    losses.append(step(x[batch], y[batch]))
                static_x, static_y = x[batches[3]], y[batches[3]]
            default.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                static_loss = step(static_x, static_y)
            batches = batches[3:]
        for batch in batches:
            static_x.copy_(x[batch])
            static_y.copy_(y[batch])
            graph.replay()
            losses.append(static_loss.clone())
        train_mse = torch.stack(losses).mean().item()
        val_mse, val_mae = validation(model, splits['val'])
        updates = int(next(iter(opt.state.values()))['step'].item())
        assert updates == epoch * num_batches
        if val_mse < best:
            best = val_mse
            state = {k: tensor.detach().cpu() for k, tensor in model.state_dict().items()}
            torch.save(dict(seed=seed, epoch=epoch, val_mse=val_mse, model=state), path)
        log(dict(event='epoch', seed=seed, epoch=epoch, updates=updates, train_mse=train_mse,
                 val_mse=val_mse, val_mae=val_mae, seconds=time.perf_counter() - started))
        if epoch >= 3:
            opt.param_groups[0]['lr'].mul_(0.9)
    log(dict(event='training_complete', seed=seed, epochs=epochs, updates=epochs * num_batches))


@torch.inference_mode()
def benchmark(models, x, repeats):
    names = tuple(models)
    x = x.contiguous()
    times = {name: [] for name in names}
    peak = dict.fromkeys(names, 0.0)
    for model in models.values():
        for _ in range(5):
            model(x)
    torch.cuda.synchronize()
    for run in range(repeats):
        index = run % len(names)
        for name in names[index:] + names[:index]:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            started = time.perf_counter()
            models[name](x)
            torch.cuda.synchronize()
            times[name].append(1000 * (time.perf_counter() - started))
            peak[name] = max(peak[name], (torch.cuda.max_memory_allocated() - base) / 2**20)
    return {k: dict(median_ms=statistics.median(v), p25_ms=float(np.quantile(v, .25)),
                    p75_ms=float(np.quantile(v, .75)), peak_extra_mib=peak[k]) for k, v in times.items()}


@torch.inference_mode()
def verify(models, split):
    x, y = split
    names = tuple(models)
    totals = torch.zeros((len(names), 3), device='cuda', dtype=torch.float64)
    maximum = torch.zeros(len(names), device='cuda')
    for features, labels in zip(x.split(BATCH), y.split(BATCH)):
        features = features.contiguous()
        baseline = models['original'](features)
        for i, (name, model) in enumerate(models.items()):
            predicted = baseline if name == 'original' else model(features)
            assert predicted.shape == labels.shape
            diff = predicted - labels
            shift = (predicted - baseline).abs()
            totals[i, 0] += diff.square().sum(dtype=torch.float64)
            totals[i, 1] += diff.abs().sum(dtype=torch.float64)
            totals[i, 2] += shift.sum(dtype=torch.float64)
            maximum[i] = torch.maximum(maximum[i], shift.max())
    values = (totals / y.numel()).tolist()
    report = {}
    for name, (mse, mae, mean_abs), max_abs in zip(names, values, maximum.tolist()):
        delta_mse = mse - values[0][0]
        delta_mae = mae - values[0][1]
        assert abs(delta_mse) < 1e-6 and abs(delta_mae) < 1e-6
        report[name] = dict(mse=mse, mae=mae, delta_mse=delta_mse, delta_mae=delta_mae,
                            mean_abs_prediction_delta=mean_abs, max_abs_prediction_delta=max_abs)
    return report


@torch.inference_mode()
def evaluate_pair(model, splits, repeats):
    torch.backends.cuda.matmul.allow_tf32 = False
    model.eval()
    models = {'original': model, 'folded': FoldedXLinear(model, 'temporal_fold'),
              'split': FoldedXLinear(model, 'fold_split_matmul'), 'tiled': TiledFoldedXLinear(model, 256)}
    sample = splits['val'][0][::97][:16]
    timings = {str(b): benchmark(models, sample[:b], repeats) for b in (1, 16)}
    accuracy = verify(models, splits['test'])
    return dict(accuracy=accuracy, timing=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--seeds', nargs='+', type=int, default=[2025, 2026, 2027])
    parser.add_argument('--timing-repeats', type=int, default=41)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    splits = read_splits(args.data.resolve())
    config = dict(seeds=args.seeds, epochs=args.epochs, train_batch=BATCH, width=WIDTH, temporal_width=TEMPORAL_WIDTH,
                  channels=CHANNELS, history_steps=HISTORY, forecast_steps=HORIZON, traffic_sha256=TRAFFIC_SHA256,
                  precision_training='BF16 autocast with FP32 parameters and fused Adam',
                  precision_inference='FP32 with TF32 disabled', timing_repeats=args.timing_repeats,
                  input_windows={name: len(v[0]) for name, v in splits.items()}, gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), cuda=torch.version.cuda, python=sys.version.split()[0])
    (args.output / 'protocol.json').write_text(json.dumps(config, indent=2), encoding='utf8')

    for seed in args.seeds:
        log_path = args.output / f'seed-{seed}.jsonl'
        checkpoint = args.output / f'seed-{seed}.pt'
        prior = [json.loads(row) for row in log_path.read_text(encoding='utf8').splitlines()] if log_path.exists() else []
        if prior and prior[-1]['event'] == 'paired_result':
            assert prior[-1]['epochs'] == args.epochs
            continue
        trained = checkpoint.is_file() and any(r['event'] == 'training_complete' and r['epochs'] == args.epochs for r in prior)

        with log_path.open('a' if trained else 'w', encoding='utf8') as handle:
            def log(fields):
                line = json.dumps(fields, allow_nan=False)
                print(line, file=handle, flush=True)
                print(line, flush=True)

            model = make_model(seed)
            if not trained:
                train_model(model, splits, seed, args.epochs, checkpoint, log)
            state = torch.load(checkpoint, map_location='cpu', weights_only=True)
            assert state['seed'] == seed
            model.load_state_dict(state['model'])
            torch.cuda.empty_cache()
            log(dict(event='paired_result', seed=seed, epochs=args.epochs, best_epoch=state['epoch'],
                     validation_mse=state['val_mse'], **evaluate_pair(model, splits, args.timing_repeats)))
            del model
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
