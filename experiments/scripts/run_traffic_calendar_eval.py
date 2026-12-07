import argparse
import hashlib
import json
import statistics
from pathlib import Path

import torch
from torch import nn

from traffic_calendar_diagnostic import WORK, RUN, L, H, base, load_inputs, templates, windows
from run_traffic_calendar_train import WIDTH


def trained_checkpoint(seed, variant):
    if variant == 'full':
        return WORK / 'traffic-main-innovation' / f'seed-{seed}.pt'
    return RUN / f'seed-{seed}' / variant / 'checkpoint.pt'


def make_variant(seed, variant):
    base.WIDTH = 2048 if variant == 'full' else WIDTH
    net = base.make_model(seed).eval()
    path = trained_checkpoint(seed, variant)
    state = torch.load(path, weights_only=True, map_location='cpu')
    assert state['seed'] == seed
    net.load_state_dict(state['model'])
    return net, dict(seed=seed, selected_epoch=state['epoch'], validation_mse=state['val_mse'],
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest())


class CalendarResidual(nn.Module):
    def __init__(self, net, table):
        super().__init__()
        self.net = net
        self.register_buffer('table', table)

    def forward(self, history, clock):
        signal = self.table[clock[:, :L]]
        prediction = self.net(history - signal)
        return prediction.add_(self.table[clock[:, L:]])


@torch.inference_mode()
def evaluate(models, raw_windows, clock):
    channels = raw_windows.shape[2]
    totals = torch.zeros((len(models), H // 24, 2), device='cuda', dtype=torch.float64)
    for w, phase in zip(raw_windows.split(base.BATCH), clock.split(base.BATCH)):
        history, target = w[:, :L].contiguous(), w[:, L:]
        for i, model in enumerate(models.values()):
            delta = (model(history, phase) - target).reshape(len(w), H // 24, 24, channels)
            totals[i, :, 0].add_(delta.square().sum(dim=(0, 2, 3), dtype=torch.float64))
            totals[i, :, 1].add_(delta.abs().sum(dim=(0, 2, 3), dtype=torch.float64))
    totals /= len(raw_windows) * 24 * channels
    assert torch.isfinite(totals).all()
    return {name: dict(mse=row[:, 0].mean().item(), mae=row[:, 1].mean().item(),
                       by_day=[dict(day=j, mse=v[0], mae=v[1]) for j, v in enumerate(row.tolist(), 1)])
            for name, row in zip(models, totals)}


def summarize(trials):
    summary = {}
    for name in dict.fromkeys(name for trial in trials for name in trial['accuracy']):
        matched = [trial for trial in trials if name in trial['accuracy']]
        vals = [trial['accuracy'][name] for trial in matched]
        summary[name] = {metric: {'mean': statistics.mean(v[metric] for v in vals),
                                  'sample_sd': statistics.stdev(v[metric] for v in vals) if len(vals)>1 else None}
                         for metric in ('mse', 'mae')}
        summary[name]['seeds'] = [trial['seed'] for trial in matched]
        if 'timing' in matched[0]:
            summary[name]['timing'] = {
                batch: {
                    metric: {'mean': statistics.mean(trial['timing'][batch][name][metric] for trial in matched),
                             'sample_sd': statistics.stdev(trial['timing'][batch][name][metric] for trial in matched)
                             if len(matched)>1 else None}
                    for metric in ('median_ms', 'peak_extra_mib')
                } for batch in matched[0]['timing'] if name in matched[0]['timing'][batch]
            }
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['val','test'], default='val')
    parser.add_argument('--seeds', type=int, nargs='+', default=[2025])
    parser.add_argument('--repeats', type=int, default=41)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    values, phases, bounds = load_inputs()
    table = templates(values, phases, bounds['train'][1])['week_median']
    a, b = bounds[args.split]
    data = windows(values, {args.split: (a, b)})[args.split]
    clock = phases[a:b].unfold(0, L + H, 1)
    va, vb = bounds['val']
    sample = windows(values, {'val': (va, vb)})['val'][::97][:16, :L].contiguous()
    sample_phase = phases[va:vb].unfold(0, L + H, 1)[::97][:16].contiguous()
    trials = []
    for seed in args.seeds:
        net, receipt = {}, {}
        for variant in ('full', 'narrow', 'calendar'):
            if variant != 'narrow' or trained_checkpoint(seed, variant).is_file():
                net[variant], receipt[variant] = make_variant(seed, variant)
        tiled = {key: base.TiledFoldedXLinear(value, 256) for key, value in net.items()}
        calendar_tiled = CalendarResidual(tiled['calendar'], table)
        def anchor(x, clocks):
            return tiled['full'](x)
        def plain(x, clocks):
            return tiled['narrow'](x)
        def reference(x, clocks):
            return net['full'](x)
        def seasonal(x, clocks):
            return table[clocks[:, L:]]
        accuracy_models = dict(full=anchor, calendar=calendar_tiled, calendar_only=seasonal)
        if 'narrow' in tiled:
            accuracy_models['narrow'] = plain
        if args.split == 'test':
            accuracy_models['author_implementation'] = reference
        trial = dict(seed=seed, weights=receipt, accuracy=evaluate(accuracy_models, data, clock))
        if args.split == 'test':
            timing = {}
            for batch in (1, 16):
                if batch == 1:
                    opt = {key: base.FoldedXLinear(value) for key, value in net.items()}
                    calendar = CalendarResidual(opt['calendar'], table)
                else:
                    opt = tiled
                    calendar = calendar_tiled
                clock_batch = sample_phase[:batch]
                methods = dict(author_implementation=net['full'],
                               full=opt['full'], calendar=lambda x: calendar(x, clock_batch))
                if 'narrow' in opt:
                    methods['narrow'] = opt['narrow']
                timing[str(batch)] = base.benchmark(methods, sample[:batch], args.repeats)
            trial['timing'] = timing
        trials.append(trial)
        print(seed, json.dumps(trial['accuracy']), flush=True)
        del accuracy_models, calendar_tiled, tiled, net
        torch.cuda.empty_cache()
    result = dict(split=args.split, windows=len(data), seeds=args.seeds, repetitions=args.repeats,
                  trials=trials, summary=summarize(trials))
    name = 'evaluation-' + args.split + '-' + '-'.join(map(str,args.seeds)) + '.json'
    (RUN / name).write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
