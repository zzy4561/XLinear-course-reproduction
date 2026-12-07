import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


CHANNELS = 862
GROUP_SIZE = 32
METHODS = ('dense', 'own', 'random', 'pearson', 'innovation', 'innovation_message')


def affinity(values, dates, innovations):
    if innovations:
        hour = dates.dt.day_of_week.to_numpy() * 24 + dates.dt.hour.to_numpy()
        seasonal = pd.DataFrame(values).groupby(hour).mean().reindex(range(168)).to_numpy()
        delta = values - seasonal[hour]
        phi = np.sum(delta[1:] * delta[:-1], axis=0) / np.maximum(np.sum(delta[:-1]**2, axis=0), 1e-8)
        values = delta[1:] - np.clip(phi, -1, 1) * delta[:-1]
    values = values - values.mean(axis=0)
    values /= np.maximum(np.linalg.norm(values, axis=0), 1e-6)
    return values.T @ values


def balanced_groups(scores):
    scores = scores.copy()
    np.fill_diagonal(scores, 0)
    remaining = np.ones(CHANNELS, dtype=bool)
    order = []
    seed_strength = np.partition(scores, -8, axis=1)[:, -8:].sum(axis=1)
    while remaining.any():
        first = int(np.argmax(np.where(remaining, seed_strength, -np.inf)))
        group = [first]
        remaining[first] = False
        relevance = scores[first].copy()
        while len(group) < GROUP_SIZE and remaining.any():
            next_sensor = int(np.argmax(np.where(remaining, relevance, -np.inf)))
            group.append(next_sensor)
            remaining[next_sensor] = False
            relevance += scores[next_sensor]
        order.extend(group)
    return np.asarray(order, dtype=np.int64)


def within_group_mean(scores, order):
    chunks = np.split(order, np.arange(GROUP_SIZE, CHANNELS, GROUP_SIZE))
    pairs = [scores[np.ix_(g, g)][np.triu_indices(len(g), 1)] for g in chunks]
    return float(np.concatenate(pairs).mean())


class SelectedVariableGate(nn.Module):
    def __init__(self, order, dropout, neighbor_message=False):
        super().__init__()
        n_groups = math.ceil(CHANNELS / GROUP_SIZE)
        padding = n_groups * GROUP_SIZE - CHANNELS
        self.groups = n_groups
        self.neighbor_message = neighbor_message
        self.register_buffer('order', torch.tensor(np.pad(order, (0, padding))))
        self.register_buffer('undo_order', torch.tensor(np.argsort(order)))
        self.register_buffer('valid', (torch.arange(n_groups * GROUP_SIZE) < CHANNELS).reshape(n_groups, GROUP_SIZE))
        self.register_buffer('other_count', self.valid.sum(dim=-1, keepdim=True) - 1)
        self.gate = nn.Sequential(nn.Linear(2 * GROUP_SIZE + 1, 16), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(16, GROUP_SIZE), nn.Sigmoid())

    def forward(self, emb, tokens):
        shape = (*emb.shape[:-1], self.groups, GROUP_SIZE)
        local = emb.index_select(-1, self.order).reshape(shape) * self.valid
        local_tokens = tokens.index_select(-1, self.order).reshape(shape) * self.valid
        global_context = emb.mean(dim=-1, keepdim=True).unsqueeze(-2).expand(*shape[:-1], 1)
        weights = self.gate(torch.cat((local, local_tokens, global_context), dim=-1))
        selected = local_tokens * weights
        if self.neighbor_message:
            neighbors = (local.sum(dim=-1, keepdim=True) - local) / self.other_count
            selected = selected + (1 - weights) * neighbors
        return selected.flatten(-2).index_select(-1, self.undo_order)


class PooledVariableGate(nn.Module):
    def __init__(self, order, dropout):
        super().__init__()
        self.groups = math.ceil(CHANNELS / GROUP_SIZE)
        padded_count = self.groups * GROUP_SIZE
        self.register_buffer('order', torch.tensor(np.pad(order, (0, padded_count - CHANNELS))))
        self.register_buffer('valid', (torch.arange(padded_count) < CHANNELS).reshape(self.groups, GROUP_SIZE))
        self.register_buffer('counts', self.valid.sum(dim=-1))
        self.gate = nn.Sequential(nn.Linear(2 * self.groups, 64), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(64, CHANNELS), nn.Sigmoid())

    def pool(self, x):
        grouped = x.index_select(-1, self.order).reshape(*x.shape[:-1], self.groups, GROUP_SIZE)
        return (grouped * self.valid).sum(dim=-1) / self.counts

    def forward(self, emb, tokens):
        pooled = torch.cat((self.pool(emb), self.pool(tokens)), dim=-1)
        return tokens * self.gate(pooled)


def dense_tokens(gate, emb, tokens):
    x = torch.cat((emb, tokens), dim=-1)
    hidden = gate.weight[2](gate.weight[1](gate.weight[0](x)))
    last = gate.weight[3]
    weights = F.linear(hidden, last.weight[CHANNELS:], last.bias[CHANNELS:]).sigmoid()
    return tokens * weights


def make_model(model_module, method, order, d_model, temporal_width):
    config = SimpleNamespace(seq_len=96, pred_len=96, d_model=d_model, enc_in=CHANNELS,
                             c_ff=64, t_ff=temporal_width, usenorm=1, embed_dropout=0.1,
                             head_dropout=0.7, t_dropout=0.1, c_dropout=0.1, features='M')
    model = model_module.Model(config)
    if method == 'dense':
        return model

    class Backbone(nn.Module):
        def __init__(self, source):
            super().__init__()
            self.projection = source.projection
            self.glob_token = source.glob_token
            self.en_attention = source.en_attention
            if method == 'pruned':
                self.gate = source.ex_attention
            elif method in ('pooled', 'pooled_graph'):
                self.gate = PooledVariableGate(order, config.c_dropout)
            elif method != 'own':
                self.gate = SelectedVariableGate(order, config.c_dropout, method == 'innovation_message')

        def forward(self, x):
            emb = self.projection(x)
            global_token = self.glob_token.expand(x.shape[0], -1, -1)
            own, tokens = self.en_attention(torch.cat((emb, global_token), dim=-1)).split(d_model, dim=-1)
            if method == 'pruned':
                tokens = dense_tokens(self.gate, emb.transpose(1, 2), tokens.transpose(1, 2)).transpose(1, 2)
            elif method != 'own':
                tokens = self.gate(emb.transpose(1, 2), tokens.transpose(1, 2)).transpose(1, 2)
            return torch.cat((own, tokens), dim=-1)

    model.backbone = Backbone(model.backbone)
    return model


def get_windows(data, from_row, through_row, forecast_context):
    start = from_row - 96 if forecast_context else from_row
    windows = data[start:through_row].unfold(0, 192, 1).transpose(1, 2)
    return windows[:, :96], windows[:, 96:]


@torch.inference_mode()
def evaluate(model, split, batch_size):
    model.eval()
    x, y = split
    squared, absolute = [], []
    for features, targets in zip(x.split(batch_size), y.split(batch_size)):
        error = model(features.contiguous()) - targets
        squared.append(error.square().sum(dtype=torch.float64))
        absolute.append(error.abs().sum(dtype=torch.float64))
    return [torch.stack(values).sum().item() / y.numel() for values in (squared, absolute)]


def fit(model, splits, batch_size, epochs, seed, progress, graph_edges=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=torch.tensor(1e-4, device='cuda'), fused=True, capturable=True)
    x, y = splits['train']
    rng = torch.Generator(device='cuda').manual_seed(seed)
    n_batches = len(x) // batch_size
    graph = None
    best_loss = float('inf')
    started = time.perf_counter()

    def update(features, targets):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(features)
        loss = F.mse_loss(prediction, targets)
        if graph_edges is not None:
            errors = prediction - targets
            differences = errors - errors.index_select(-1, graph_edges)
            loss = loss + 0.05 * differences.abs().mean()
        loss.backward()
        optimizer.step()

    for epoch in range(1, epochs + 1):
        model.train()
        indices = torch.randperm(len(x), generator=rng, device='cuda')[:n_batches * batch_size]
        for index, batch in enumerate(indices.split(batch_size)):
            if epoch == 1 and index < 3:
                update(x[batch], y[batch])
                continue
            if graph is None:
                features, targets = x[batch], y[batch]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update(features, targets)
            features.copy_(x[batch])
            targets.copy_(y[batch])
            graph.replay()
        mse, mae = evaluate(model, splits['val'], batch_size)
        progress(dict(epoch=epoch, val_mse=mse, val_mae=mae, seconds=time.perf_counter() - started))
        if mse < best_loss:
            best_loss, best_epoch = mse, epoch
            best_weights = copy.deepcopy(model.state_dict())
        if epoch >= 3:
            optimizer.param_groups[0]['lr'].mul_(0.9)
    updates = int(next(iter(optimizer.state.values()))['step'].item())
    assert updates == epochs * n_batches, updates
    model.load_state_dict(best_weights)
    test_mse, test_mae = evaluate(model, splits['test'], batch_size)
    return dict(val_mse=best_loss, best_epoch=best_epoch, test_mse=test_mse, test_mae=test_mae,
                updates=updates, params=sum(p.numel() for p in model.parameters()),
                seconds=time.perf_counter() - started)


@torch.inference_mode()
def benchmark(fn, repeats=21):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    allocated = torch.cuda.memory_allocated()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(1000 * (time.perf_counter() - start))
    return dict(median_ms=statistics.median(times), p25_ms=float(np.quantile(times, 0.25)),
                p75_ms=float(np.quantile(times, 0.75)),
                peak_extra_mib=(torch.cuda.max_memory_allocated() - allocated) / 2**20)


@torch.inference_mode()
def profile(model_module, order, x):
    results = {}
    for d_model, width in ((128, 64), (2048, 400)):
        saved = {}
        for method in ('dense', 'pruned', 'innovation', 'innovation_message', 'pooled'):
            torch.manual_seed(2025)
            model = make_model(model_module, method, order, d_model, width).cuda().eval()
            if method == 'dense':
                torch.backends.cuda.matmul.allow_tf32 = False
                dense_output = model(x)
            if method == 'pruned':
                torch.backends.cuda.matmul.allow_tf32 = False
                pruned_output = model(x)
                saved['pruned_max_output_delta'] = float((pruned_output - dense_output).abs().max())
                torch.testing.assert_close(pruned_output, dense_output, atol=2e-6, rtol=2e-6)
            torch.backends.cuda.matmul.allow_tf32 = True
            saved[method] = {'end_to_end': benchmark(lambda: model(x))}
            emb = model.backbone.projection(x.transpose(1, 2)).transpose(1, 2)
            tokens = model.backbone.glob_token.transpose(1, 2)
            if method == 'dense':
                saved[method]['variable_gate'] = benchmark(
                    lambda: model.backbone.ex_attention(torch.cat((emb, tokens), dim=-1))[..., CHANNELS:])
            elif method == 'pruned':
                saved[method]['variable_gate'] = benchmark(lambda: dense_tokens(model.backbone.gate, emb, tokens))
            else:
                saved[method]['variable_gate'] = benchmark(lambda: model.backbone.gate(emb, tokens))
            del model
        results[str(d_model)] = saved
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', nargs='+', default=[2025, 2026], type=int)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--methods', nargs='+', choices=(*METHODS, 'pooled', 'pooled_graph'), default=METHODS)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from models import XLinear

    torch.backends.cuda.matmul.allow_tf32 = True
    frame = pd.read_csv(args.data)
    assert frame.shape == (17544, 863)
    dates = pd.to_datetime(frame['date'])
    data = frame.drop(columns='date').to_numpy(dtype=np.float32)
    assert np.isfinite(data).all()
    n_train = int(0.7 * len(data))
    begin_test = len(data) - int(0.2 * len(data))
    center, scale = data[:n_train].mean(axis=0), data[:n_train].std(axis=0)
    train = data[:n_train]
    scores = {k: affinity(train.copy(), dates.iloc[:n_train], k == 'innovation') for k in ('pearson', 'innovation')}
    orders = {k: balanced_groups(v) for k, v in scores.items()}
    orders['random'] = np.random.default_rng(2025).permutation(CHANNELS)
    graph_scores = scores['innovation'].copy()
    np.fill_diagonal(graph_scores, -np.inf)
    edges = torch.tensor(graph_scores.argmax(axis=1), device='cuda')
    assert all(np.array_equal(np.sort(v), np.arange(CHANNELS)) for v in orders.values())
    data = torch.tensor((data - center) / np.maximum(scale, 1e-10), device='cuda')
    splits = {'train': get_windows(data, 0, n_train, False),
              'val': get_windows(data, n_train, begin_test, True),
              'test': get_windows(data, begin_test, len(data), True)}
    args.output.mkdir(parents=True, exist_ok=True)
    x = splits['val'][0][:1].contiguous()
    info = dict(dataset_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                splits={k: len(v[0]) for k, v in splits.items()},
                group_scores={name: {k: within_group_mean(s, order) for k, s in scores.items()}
                              for name, order in orders.items()},
                group_size=GROUP_SIZE, dtype='float32 with TF32 permitted', gpu=torch.cuda.get_device_name(),
                torch_version=torch.__version__, profile_batch_size=1, profile=profile(XLinear, orders['innovation'], x))
    (args.output / 'diagnostics.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    print('Diagnostics', json.dumps(info), flush=True)
    for seed in args.seed:
        for method in args.methods:
            filepath = args.output / f'{method}-{seed}.jsonl'
            if filepath.exists():
                rows = [json.loads(t) for t in filepath.read_text(encoding='utf8').splitlines()]
                if rows and 'test_mse' in rows[-1] and rows[-1]['epochs'] == args.epochs:
                    continue
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            order = orders.get('innovation' if method in ('innovation_message', 'pooled', 'pooled_graph') else method)
            model = make_model(XLinear, method, order, d_model=128, temporal_width=64).cuda()
            with filepath.open('w', encoding='utf8') as handle:
                def log(fields):
                    line = json.dumps(dict(seed=seed, method=method, epochs=args.epochs, **fields), allow_nan=False)
                    print(line, file=handle, flush=True)
                    print(line, flush=True)

                log(fit(model, splits, batch_size=16, epochs=args.epochs, seed=seed, progress=log,
                        graph_edges=edges if method == 'pooled_graph' else None))
            del model


if __name__ == '__main__':
    main()
