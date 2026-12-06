import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from official import ROOT

sys.path.insert(0, str(ROOT))
from data_provider.data_loader import Dataset_ETT_hour
from models.XLinear import Model

METHODS = ('original', 'tied', 'narrow', 'dlinear', 'seasonal')


class TiedTemporalGate(nn.Module):
    def __init__(self, gate):
        super().__init__()
        self.encoder = gate.weight[0]
        self.decoder_bias = gate.weight[3].bias
        self.scale = math.sqrt(self.encoder.in_features / self.encoder.out_features)
        self.dropout = gate.weight[2]

    def forward(self, x):
        hidden = self.dropout(self.encoder(x).relu())
        logits = F.linear(hidden, self.encoder.weight.T * self.scale, self.decoder_bias)
        return x * logits.sigmoid()


class DLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.trend = nn.Linear(96, 96)
        self.residual = nn.Linear(96, 96)

    def forward(self, x):
        y = x[:, :, -1]
        extended = F.pad(y[:, None], (12, 12), mode='replicate')
        trend = F.avg_pool1d(extended, 25, stride=1)[:, 0]
        return (self.trend(trend) + self.residual(y - trend)).unsqueeze(-1)


class SeasonalNaive(nn.Module):
    def forward(self, x):
        return x[:, -24:, -1:].repeat(1, 4, 1)


def load_splits(dataset, device):
    splits = {}
    for flag in ('train', 'val', 'test'):
        data = Dataset_ETT_hour(ROOT / 'dataset', flag=flag, size=[96, 48, 96],
                                features='MS', data_path=f'{dataset}.csv', timeenc=1)
        values = torch.tensor(data.data_x, device=device, dtype=torch.float32)
        windows = values.unfold(0, 192, 1).transpose(1, 2)
        splits[flag] = (windows[:, :96], windows[:, 96:, -1:])
    return splits


@torch.no_grad()
def evaluate(model, split, batch_size, shuffle=None):
    model.eval()
    features, labels = split
    count = len(features) // batch_size * batch_size
    idx = torch.arange(count, device=features.device) if shuffle is None else shuffle[:count]
    squared, absolute = [], []
    for batch in idx.split(batch_size):
        diff = model(features[batch]) - labels[batch]
        squared.append(diff.square().mean())
        absolute.append(diff.abs().mean())
    return torch.stack(squared).mean().item(), torch.stack(absolute).mean().item()


def optimizer_step(model, optimizer, features, labels):
    optimizer.zero_grad(set_to_none=True)
    loss = F.mse_loss(model(features), labels)
    loss.backward()
    optimizer.step()
    return loss.detach()


def run(method, dataset, seed, device, logger, graph_mode=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    primary = dataset == 'ETTh1'
    width = 128 if primary else 64
    config = SimpleNamespace(seq_len=96, pred_len=96, d_model=512 if primary else 256,
                             enc_in=7, c_ff=7, t_ff=width // 2 if method == 'narrow' else width,
                             usenorm=1, embed_dropout=0., head_dropout=.2 if primary else .4,
                             t_dropout=0., c_dropout=0., features='MS')
    if method == 'seasonal':
        model = SeasonalNaive()
    elif method == 'dlinear':
        model = DLinear()
    else:
        model = Model(config)
        if method == 'tied':
            model.backbone.temproal = TiedTemporalGate(model.backbone.temproal)
    model = model.to(device)
    splits = load_splits(dataset, device)
    x, y = splits['train']
    batch_size = 32
    num_batches = len(x) // batch_size
    rng = torch.Generator(device=device).manual_seed(seed)
    val_permutation = torch.randperm(len(splits['val'][0]), device=device, generator=rng)
    best_epoch, best = None, math.inf
    start = time.perf_counter()
    if method != 'seasonal':
        # OneCycleLR sets the upstream optimizer's initial LR before the first epoch.
        learning_rate = 0.0001 / 25
        optimizer_lr = torch.tensor(learning_rate, device=device) if graph_mode else learning_rate
        optimizer = torch.optim.Adam(model.parameters(), lr=optimizer_lr,
                                     fused=graph_mode, capturable=graph_mode)
        graph = None
        for epoch in range(1, 31):
            model.train()
            indices = torch.randperm(len(x), device=device, generator=rng)[:num_batches * batch_size]
            batch_losses = []
            for step, batch in enumerate(indices.split(batch_size)):
                if not graph_mode or (epoch == 1 and step < 3):
                    batch_losses.append(optimizer_step(model, optimizer, x[batch], y[batch]))
                    continue
                if graph is None:
                    static_x, static_y = x[batch], y[batch]
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        static_loss = optimizer_step(model, optimizer, static_x, static_y)
                static_x.copy_(x[batch])
                static_y.copy_(y[batch])
                graph.replay()
                batch_losses.append(static_loss.clone())
            train = torch.stack(batch_losses).mean().item()
            val, val_mae = evaluate(model, splits['val'], batch_size, val_permutation)
            logger(epoch=epoch, train_mse=train, val_mse=val, val_mae=val_mae,
                   learning_rate=learning_rate, updates=epoch * num_batches)
            if val <= best:
                best_epoch, best = epoch, val
                checkpoint = copy.deepcopy(model.state_dict())
            learning_rate = 1e-4 * 0.9 ** max(0, epoch - 3)
            if graph_mode:
                optimizer_lr.fill_(learning_rate)
            else:
                optimizer.param_groups[0]['lr'] = learning_rate
        update_count = int(next(iter(optimizer.state.values()))['step'].item())
        if update_count != num_batches * 30:
            raise RuntimeError(f'Unexpected Adam update count: {update_count}')
        model.load_state_dict(checkpoint)
    mse, mae = evaluate(model, splits['test'], batch_size)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    logger(test_mse=mse, test_mae=mae, test_rmse=math.sqrt(mse), best_epoch=best_epoch,
           params=sum(p.numel() for p in model.parameters()), seconds=time.perf_counter()-start,
           updates=num_batches * 30 if method != 'seasonal' else 0,
           peak_allocated_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == 'cuda' else None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['ETTh1', 'ETTh2'], default='ETTh1')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--cuda-graph', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--seeds', type=int, nargs='+', default=[2025, 2026, 2027])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    device = torch.device(args.device)
    if args.cuda_graph is None:
        args.cuda_graph = device.type == 'cuda'
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable. Check the installed PyTorch build.')
    if args.cuda_graph and device.type != 'cuda':
        parser.error('--cuda-graph requires CUDA.')
    args.output.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for method in args.methods:
            path = args.output / f'{args.dataset}-{method}-{seed}-{device.type}.jsonl'
            with path.open('w', encoding='utf-8') as file:
                def logger(**fields):
                    record = {'dataset': args.dataset, 'method': method, 'seed': seed,
                              'device': device.type, 'cuda_graph': args.cuda_graph, **fields}
                    text = json.dumps(record, allow_nan=False)
                    print(text, file=file, flush=True)
                    if 'test_mse' in fields:
                        print(text, flush=True)

                run(method, args.dataset, seed, device, logger, args.cuda_graph)


if __name__ == '__main__':
    main()

