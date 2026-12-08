"""Measure the matched 425012 checkpoints with identical on-device test windows."""

import argparse
import json
from pathlib import Path
import statistics
import sys

import torch

from run_spee import ARCHIVE, WORK, Forecast, load_case


def load_forecast(checkpoint_path, method, device):
    from models.XLinear import Model
    from types import SimpleNamespace

    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint['method'] != method:
        raise ValueError(f'{checkpoint_path}: expected a {method} checkpoint.')
    config = SimpleNamespace(**checkpoint['config'])
    model = Model(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    return config, Forecast(model, config).to(device).eval()


@torch.inference_mode()
def timings(model, batches, warmup, repetitions):
    for i in range(warmup):
        model(batches[i % len(batches)])
    torch.cuda.synchronize()
    samples = []
    for i in range(repetitions):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        model(batches[i % len(batches)])
        end.record()
        samples.append((start, end))
    torch.cuda.synchronize()
    return [start.elapsed_time(end) for start, end in samples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', required=True, type=Path)
    parser.add_argument('--spee', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if not args.output.resolve().is_relative_to(WORK.resolve()):
        parser.error('The result must be stored in the SPEE workspace.')
    sys.path.insert(0, str(WORK / 'repository'))
    from data_provider.data_factory import data_dict

    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device('cuda')
    cfg, original = load_forecast(args.original, 'original', device)
    cmp, spee = load_forecast(args.spee, 'spee', device)
    if {k: v for k, v in vars(cfg).items() if k != 'spee_mode'} != {
        k: v for k, v in vars(cmp).items() if k != 'spee_mode'
    } or (cfg.data_path, cfg.seq_len, cfg.pred_len, cfg.features) != ('do_425012.csv', 96, 96, 'MS'):
        raise ValueError('Use the matching DO425012 MS 96→96 checkpoint pair.')
    path = ARCHIVE / 'dl12-data/dataset/environment' / cfg.data_path
    splits, fingerprint = load_case(path, cfg, device, data_dict)
    inputs = splits['test'][0]
    batches = [inputs[i:i + cfg.batch_size].contiguous()
               for i in range(0, 16 * cfg.batch_size, cfg.batch_size)]
    logs = {'original': [], 'spee': []}
    for sequence in ((('original', original), ('spee', spee)),
                     (('spee', spee), ('original', original))):
        for name, model in sequence:
            logs[name].extend(timings(model, batches, warmup=50, repetitions=256))
    medians = {name: statistics.median(samples) for name, samples in logs.items()}
    result = dict(
        dataset='425012', input_length=96, horizon=96, features='MS', batch_size=cfg.batch_size,
        data_sha256=fingerprint, hardware=torch.cuda.get_device_name(), torch_version=torch.__version__,
        execution='FP32 eager CUDA events, equal fixed on-device full test batches, AB/BA',
        original_checkpoint=str(args.original.resolve()), spee_checkpoint=str(args.spee.resolve()),
        median_ms=medians, mean_ms={name: statistics.mean(samples) for name, samples in logs.items()},
        spee_overhead_pct=100 * (medians['spee'] / medians['original'] - 1), per_call_ms=logs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'per_call_ms'}))


if __name__ == '__main__':
    main()
