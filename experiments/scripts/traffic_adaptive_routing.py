import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from traffic_gate_pilot import (
    CHANNELS, PooledVariableGate, affinity, balanced_groups,
    evaluate, fit, get_windows, make_model,
)


CANDIDATES = 24
KEPT = 4
ROUTER_WIDTH = 8


def directed_candidates(train, dates):
    hour = dates.dt.day_of_week.to_numpy() * 24 + dates.dt.hour.to_numpy()
    seasonal = pd.DataFrame(train).groupby(hour).mean().reindex(range(168)).to_numpy()
    delta = train - seasonal[hour]
    phi = (delta[1:] * delta[:-1]).sum(axis=0) / np.maximum((delta[:-1]**2).sum(axis=0), 1e-8)
    innovations = delta[1:] - phi.clip(-1, 1) * delta[:-1]

    def normalize(x):
        x = x - x.mean(axis=0)
        return x / np.maximum(np.linalg.norm(x, axis=0), 1e-6)

    scores = np.zeros((CHANNELS, CHANNELS), dtype=np.float32)
    for lag in (1, 3, 6):
        corr = normalize(innovations[lag:]).T @ normalize(innovations[:-lag])
        use = np.abs(corr) > np.abs(scores)
        scores[use] = corr[use]
    ranks = np.abs(scores)
    np.fill_diagonal(ranks, -np.inf)
    order = np.argsort(-ranks, axis=1, kind='stable')[:, :CANDIDATES].copy()
    strengths = np.take_along_axis(scores, order, axis=1)
    return order, strengths


class HistoryRouter(nn.Module):
    def __init__(self, candidate_ids, strengths, d_model, adaptive):
        super().__init__()
        self.adaptive = adaptive
        self.force_static = False
        self.return_soft = False
        self.register_buffer('candidate_ids', torch.tensor(candidate_ids))
        self.register_buffer('prior', torch.tensor(np.abs(strengths) * 2))
        self.register_buffer('sign', torch.tensor(np.sign(strengths)))
        self.values = nn.Linear(96, ROUTER_WIDTH)
        self.output = nn.Linear(ROUTER_WIDTH, d_model, bias=False)
        nn.init.normal_(self.output.weight, std=0.015)
        self.query = nn.Linear(ROUTER_WIDTH, ROUTER_WIDTH, bias=False)
        self.key = nn.Linear(ROUTER_WIDTH, ROUTER_WIDTH, bias=False)

    def scores(self, values):
        query = self.query(values)
        keys = self.key(values).index_select(1, self.candidate_ids.flatten()).unflatten(1, (CHANNELS, CANDIDATES))
        return (query.unsqueeze(2) * keys).sum(dim=-1) / math.sqrt(ROUTER_WIDTH) + self.prior

    @staticmethod
    def take_values(values, ids):
        batches = torch.arange(values.shape[0], device=values.device)[:, None, None]
        return values[batches, ids]

    def forward(self, normalized_history):
        values = self.values(normalized_history)
        if (not self.adaptive) or self.force_static:
            ids = self.candidate_ids[:, :KEPT]
            selected = values.index_select(1, ids.reshape(-1)).unflatten(1, (CHANNELS, KEPT))
            weights = self.prior[:, :KEPT].softmax(-1) * self.sign[:, :KEPT]
            mixture = (selected * weights.unsqueeze(-1)).sum(dim=2)
        else:
            scores = self.scores(values)
            if self.training or self.return_soft:
                all_values = values.index_select(1, self.candidate_ids.flatten()).unflatten(1, (CHANNELS, CANDIDATES))
                soft_weights = scores.softmax(-1) * self.sign
                soft_mix = (all_values * soft_weights.unsqueeze(-1)).sum(dim=2)
            if self.return_soft:
                return self.output(soft_mix)
            chosen_scores, ranks = scores.topk(KEPT, dim=-1, sorted=False)
            ids = self.candidate_ids.expand(values.shape[0], -1, -1).gather(-1, ranks)
            signs = self.sign.expand(values.shape[0], -1, -1).gather(-1, ranks)
            hard_weights = chosen_scores.softmax(-1) * signs
            hard_mix = (self.take_values(values, ids) * hard_weights.unsqueeze(-1)).sum(dim=2)
            # Hard forward budget with a continuous ranking gradient for all 24 candidates.
            mixture = hard_mix.detach() + (soft_mix - soft_mix.detach()) if self.training else hard_mix
        return self.output(mixture)


class RoutedBackbone(nn.Module):
    def __init__(self, source, order, candidate_ids, strengths, d_model, adaptive):
        super().__init__()
        self.width = d_model
        self.projection = source.projection
        self.glob_token = source.glob_token
        self.en_attention = source.en_attention
        self.gate = PooledVariableGate(order, dropout=0.1)
        self.router = HistoryRouter(candidate_ids, strengths, d_model, adaptive)

    def forward(self, x):
        emb = self.projection(x)
        initial = self.glob_token.expand(x.shape[0], -1, -1)
        own, token = self.en_attention(torch.cat((emb, initial), dim=-1)).split(self.width, dim=-1)
        summary = self.gate(emb.transpose(1, 2), token.transpose(1, 2)).transpose(1, 2)
        return torch.cat((own, summary + self.router(x)), dim=-1)


class CommutedBackbone(nn.Module):
    """Inference-only algebraic rewrite of the original dense variable gate."""

    def __init__(self, source, width):
        super().__init__()
        self.width = width
        self.source = source

    def forward(self, x):
        source = self.source
        emb = source.projection(x)
        initial = source.glob_token.expand(x.shape[0], -1, -1)
        own, token = source.en_attention(torch.cat((emb, initial), dim=-1)).split(self.width, dim=-1)
        projection = source.projection[0]
        input_map, _, _, output_map, _ = source.ex_attention.weight
        cross_weight, token_weight = input_map.weight.split(CHANNELS, dim=1)
        mixed_x = F.linear(x.transpose(1, 2), cross_weight).transpose(1, 2)
        projected_mix = F.linear(mixed_x, projection.weight).transpose(1, 2)
        bias = projection.bias[:, None] * cross_weight.sum(dim=1)
        logits = projected_mix + F.linear(token.transpose(1, 2), token_weight, input_map.bias) + bias
        scale = F.linear(logits.relu(), output_map.weight[CHANNELS:], output_map.bias[CHANNELS:]).sigmoid()
        selected = token * scale.transpose(1, 2)
        return torch.cat((own, selected), dim=-1)


def model_factory(module, method, order, ids, strengths, d_model, temporal_width):
    if method in ('dense', 'pruned', 'pooled'):
        return make_model(module, method, order, d_model, temporal_width)
    model = make_model(module, 'dense', order, d_model, temporal_width)
    if method == 'commuted':
        model.backbone = CommutedBackbone(model.backbone, d_model)
    else:
        model.backbone = RoutedBackbone(model.backbone, order, ids, strengths, d_model, method == 'adaptive')
    return model


@torch.inference_mode()
def inspect_router(model, splits):
    router = model.backbone.router
    inputs = splits['val'][0][::47][:32].transpose(1, 2)
    x = inputs - inputs.mean(dim=-1, keepdim=True)
    x = x / (inputs.var(dim=-1, keepdim=True, unbiased=False) + 1e-5).sqrt()
    ranks = router.scores(router.values(x)).topk(KEPT, dim=-1).indices
    overlap = (ranks < KEPT).float().mean().item()
    router.force_static = True
    static_mse, static_mae = evaluate(model, splits['test'], 16)
    router.force_static = False
    router.return_soft = True
    soft_mse, soft_mae = evaluate(model, splits['test'], 16)
    router.return_soft = False
    return dict(fraction_matching_static=overlap, force_static_test_mse=static_mse,
                force_static_test_mae=static_mae, soft_all_test_mse=soft_mse, soft_all_test_mae=soft_mae)


@torch.inference_mode()
def benchmark_interleaved(models, x, repeats=41):
    names = list(models)
    timing = {name: [] for name in names}
    peak_mib = {name: 0.0 for name in names}
    x = x.contiguous()
    for name in names:
        for _ in range(5):
            models[name](x)
    torch.cuda.synchronize()
    for index in range(repeats):
        shift = index % len(names)
        for name in names[shift:] + names[:shift]:
            torch.cuda.reset_peak_memory_stats()
            start_memory = torch.cuda.memory_allocated()
            start = time.perf_counter()
            models[name](x)
            torch.cuda.synchronize()
            timing[name].append((time.perf_counter() - start) * 1000)
            extra = (torch.cuda.max_memory_allocated() - start_memory) / 2**20
            peak_mib[name] = max(peak_mib[name], extra)
    return {name: dict(median_ms=float(np.median(times)), p25_ms=float(np.quantile(times, 0.25)),
                       p75_ms=float(np.quantile(times, 0.75)), peak_extra_mib=peak_mib[name])
            for name, times in timing.items()}


@torch.inference_mode()
def run_profiles(module, inputs, order, ids, strengths, trained_checkpoint, test_split):
    report = {}
    for width, hidden in ((128, 64), (2048, 400)):
        models = {}
        for method in ('dense', 'pruned', 'commuted', 'pooled', 'static', 'adaptive'):
            torch.manual_seed(2027)
            models[method] = model_factory(module, method, order, ids, strengths, width, hidden).cuda().eval()
        if width == 128 and trained_checkpoint.is_file():
            weights = torch.load(trained_checkpoint, map_location='cuda', weights_only=True)
            models['dense'].load_state_dict(weights)
            models['pruned'].load_state_dict({k.replace('backbone.ex_attention.', 'backbone.gate.'): v
                                              for k, v in weights.items()})
            source = copy.deepcopy(models['dense'])
            source.backbone = CommutedBackbone(source.backbone, width)
            models['commuted'] = source.eval()
        torch.backends.cuda.matmul.allow_tf32 = False
        reference = models['dense'](inputs[:1])
        equivalent = models['commuted'](inputs[:1])
        torch.testing.assert_close(reference, equivalent, atol=3e-6, rtol=3e-6)
        measurements = {'commuted_max_abs_fp32_delta': float((reference - equivalent).abs().max())}
        if width == 128 and trained_checkpoint.is_file():
            dense_metrics = evaluate(models['dense'], test_split, 16)
            commuted_metrics = evaluate(models['commuted'], test_split, 16)
            assert max(abs(a - b) for a, b in zip(dense_metrics, commuted_metrics)) < 1e-6
            measurements['trained_fp32_test_mse_mae'] = {'dense': dense_metrics, 'commuted': commuted_metrics}
        torch.backends.cuda.matmul.allow_tf32 = True
        for b in (1, 16):
            measurements[str(b)] = benchmark_interleaved(models, inputs[:b])
        report[str(width)] = measurements
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', nargs='+', type=int, default=[2025, 2026, 2027])
    parser.add_argument('--methods', nargs='+', choices=['dense', 'pooled', 'static', 'adaptive'],
                        default=['static', 'adaptive'])
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--profile', action='store_true')
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from models import XLinear

    args.output.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    frame = pd.read_csv(args.data)
    dates = pd.to_datetime(frame.date)
    values = frame.drop(columns='date').to_numpy(dtype=np.float32)
    assert values.shape == (17544, CHANNELS) and np.isfinite(values).all()
    n_train = int(0.7 * len(values))
    start_test = len(values) - int(0.2 * len(values))
    train = values[:n_train]
    order = balanced_groups(affinity(train.copy(), dates.iloc[:n_train], True))
    ids, strengths = directed_candidates(train, dates.iloc[:n_train])
    assert ids.shape == (CHANNELS, CANDIDATES)
    assert not (ids == np.arange(CHANNELS)[:, None]).any()
    data = torch.tensor((values - train.mean(0)) / np.maximum(train.std(0), 1e-10), device='cuda')
    splits = {'train': get_windows(data, 0, n_train, False),
              'val': get_windows(data, n_train, start_test, True),
              'test': get_windows(data, start_test, len(values), True)}
    if args.profile:
        results = run_profiles(XLinear, splits['val'][0][:16].contiguous(), order, ids, strengths,
                               args.output / 'dense-2027.pt', splits['test'])
        (args.output / 'profile.json').write_text(json.dumps(results, indent=2), encoding='utf8')
        return
    for seed in args.seed:
        for method in args.methods:
            path = args.output / f'{method}-{seed}.jsonl'
            if path.exists():
                rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
                if rows and 'test_mse' in rows[-1] and rows[-1]['epochs'] == args.epochs:
                    continue
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            model = model_factory(XLinear, method, order, ids, strengths, 128, 64).cuda()
            with path.open('w', encoding='utf8') as handle:
                def log(fields):
                    text = json.dumps(dict(seed=seed, method=method, epochs=args.epochs, **fields), allow_nan=False)
                    print(text, file=handle, flush=True)
                    print(text, flush=True)

                receipt = fit(model, splits, batch_size=16, epochs=args.epochs, seed=seed, progress=log)
                if method == 'dense' and seed == 2027:
                    torch.save(model.state_dict(), args.output / 'dense-2027.pt')
                if method == 'adaptive':
                    receipt.update(inspect_router(model, splits))
                log(receipt)
            del model


if __name__ == '__main__':
    main()
