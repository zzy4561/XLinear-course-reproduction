import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from traffic_gate_pilot import CHANNELS, GROUP_SIZE, affinity, balanced_groups, benchmark, make_model


class ContiguousGroupGate(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.gate = source.gate
        self.groups = source.groups
        self.neighbor_message = source.neighbor_message
        self.register_buffer('other_count', source.other_count.clone())

    def forward(self, emb, tokens):
        padding = self.groups * GROUP_SIZE - CHANNELS
        shape = (*emb.shape[:-1], self.groups, GROUP_SIZE)
        local = F.pad(emb, (0, padding)).reshape(shape)
        local_tokens = F.pad(tokens, (0, padding)).reshape(shape)
        global_context = emb.mean(dim=-1, keepdim=True).unsqueeze(-2).expand(*shape[:-1], 1)
        weights = self.gate(torch.cat((local, local_tokens, global_context), dim=-1))
        result = local_tokens * weights
        if self.neighbor_message:
            neighbors = (local.sum(dim=-1, keepdim=True) - local) / self.other_count
            result = result + (1 - weights) * neighbors
        return result.flatten(-2)[..., :CHANNELS]


class SensorOrderWrapper(nn.Module):
    def __init__(self, model, order):
        super().__init__()
        self.model = copy.deepcopy(model)
        self.register_buffer('order', torch.tensor(order, device=model.backbone.glob_token.device))
        self.register_buffer('inverse', self.order.argsort())
        with torch.no_grad():
            token = self.model.backbone.glob_token
            token.copy_(token.index_select(1, self.order))
        self.model.backbone.gate = ContiguousGroupGate(self.model.backbone.gate)

    def forward(self, x):
        return self.model(x.index_select(-1, self.order)).index_select(-1, self.inverse)


@torch.inference_mode()
def device_profile(model_module, order, inputs, d_model, temporal_width):
    measurements = {}
    for method in ('dense', 'pruned', 'innovation', 'innovation_message', 'pooled'):
        torch.manual_seed(2025)
        model = make_model(model_module, method, order, d_model, temporal_width).cuda().eval()
        variants = {method: model}
        if method.startswith('innovation'):
            layout = SensorOrderWrapper(model, order).eval()
            torch.backends.cuda.matmul.allow_tf32 = False
            old = model(inputs[:1])
            new = layout(inputs[:1])
            torch.testing.assert_close(old, new, atol=3e-6, rtol=3e-6)
            measurements[f'{method}_layout_max_delta'] = float((old - new).abs().max())
            variants[f'{method}_layout'] = layout
        torch.backends.cuda.matmul.allow_tf32 = True
        for name, variant in variants.items():
            measurements[name] = benchmark(lambda: variant(inputs), repeats=41)
    return measurements


def macs(d_model, temporal_width):
    c = CHANNELS
    groups = (c + GROUP_SIZE - 1) // GROUP_SIZE
    return dict(temporal_gate=c * 4 * d_model * temporal_width, projection=c * 96 * d_model,
                output=c * 2 * d_model * 96, dense_variable=4 * c * 64 * d_model,
                pruned_variable=3 * c * 64 * d_model,
                group_variable=groups * d_model * 16 * (3 * GROUP_SIZE + 1),
                pooled_variable=(2 * groups + c) * d_model * 64)


def naive_forecasts(values, n_train, begin_test):
    mu, sigma = values[:n_train].mean(0), values[:n_train].std(0)
    data = (values - mu) / np.maximum(sigma, 1e-10)
    stats = {name: np.zeros(2, dtype=np.float64) for name in ('last', 'daily', 'weekly')}
    count = 0
    for start in range(begin_test, len(data) - 96 + 1, 64):
        starts = np.arange(start, min(start + 64, len(data) - 96 + 1))
        hours = np.arange(96)[None, :]
        target = data[starts[:, None] + hours]
        predictions = {'last': data[starts-1][:, None, :], 'daily': data[starts[:, None] + hours % 24 - 24],
                       'weekly': data[starts[:, None] + hours - 168]}
        count += target.size
        for name, prediction in predictions.items():
            errors = prediction - target
            stats[name] += [np.square(errors).sum(dtype=np.float64), np.abs(errors).sum(dtype=np.float64)]
    return {name: dict(test_mse=mse / count, test_mae=mae / count) for name, (mse, mae) in stats.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from models import XLinear

    frame = pd.read_csv(args.data)
    values = frame.drop(columns='date').to_numpy(dtype=np.float32)
    n_train = int(0.7 * len(frame))
    begin_test = len(frame) - int(0.2 * len(frame))
    train = values[:n_train]
    order = balanced_groups(affinity(train.copy(), pd.to_datetime(frame['date'].iloc[:n_train]), True))
    scaled = (values[n_train - 96:n_train + 32] - train.mean(0)) / np.maximum(train.std(0), 1e-10)
    x = torch.tensor(scaled, device='cuda').unfold(0, 96, 1).transpose(1, 2).contiguous()
    details = {'device': torch.cuda.get_device_name(), 'repetitions': 41,
               'naive_baselines': naive_forecasts(values, n_train, begin_test), 'macs_per_window': {}, 'profiles': {}}
    # Interleave model variants within each batch setting. Report synchronized wall-clock medians.
    for d_model, width in ((128, 64), (2048, 400)):
        details['macs_per_window'][str(d_model)] = macs(d_model, width)
        details['profiles'][str(d_model)] = {str(b): device_profile(XLinear, order, x[:b], d_model, width)
                                             for b in (1, 16)}
    args.output.write_text(json.dumps(details, indent=2), encoding='utf8')
    print(json.dumps(details), flush=True)


if __name__ == '__main__':
    main()
