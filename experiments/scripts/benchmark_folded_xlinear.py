import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from fold_xlinear_inference import FoldedXLinear, STRATEGIES, TiledFoldedXLinear
from traffic_adaptive_routing import CommutedBackbone, benchmark_interleaved
from traffic_gate_pilot import get_windows, make_model


def theoretical_macs(channels, history, output, width, t_hidden, c_hidden):
    temporal_first = channels * 2 * width * t_hidden
    folded_first = channels * history * t_hidden
    base = channels * history * width + channels * 2 * width * t_hidden + channels * 2 * width * output
    dense_cross = 4 * channels * c_hidden * width
    commuted_cross = channels * c_hidden * history + c_hidden * history * width + 2 * channels * c_hidden * width
    return dict(temporal_input_dense=temporal_first, temporal_input_folded=folded_first,
                total_dense=base + temporal_first + dense_cross,
                total_prior_commuted=base + temporal_first + commuted_cross,
                total_new_folded=base + folded_first + commuted_cross)


def weight_bytes(model):
    return sum(value.numel() * value.element_size() for value in model.state_dict().values())


@torch.inference_mode()
def verify_cpu(module):
    from types import SimpleNamespace

    rng = torch.Generator().manual_seed(23)
    result = {}
    for normalized in (False, True):
        cfg = SimpleNamespace(seq_len=11, pred_len=5, d_model=17, enc_in=7, c_ff=4, t_ff=9, usenorm=normalized,
                              embed_dropout=0.3, head_dropout=0.4, t_dropout=0.2, c_dropout=0.1, features='M')
        model = module.Model(cfg).double().eval()
        # Test nonuniform token weights and projection bias, not merely zero offsets.
        model.backbone.glob_token.copy_(torch.randn(model.backbone.glob_token.shape, generator=rng))
        x = torch.randn((3, 11, 7), generator=rng, dtype=torch.float64)
        expected = model(x)
        differences = {}
        for strategy in STRATEGIES:
            actual = FoldedXLinear(model, strategy)(x)
            torch.testing.assert_close(actual, expected, atol=2e-14, rtol=2e-14)
            differences[strategy] = float((expected - actual).abs().max())
        tiled = TiledFoldedXLinear(model, 6)(x)
        torch.testing.assert_close(tiled, expected, atol=2e-14, rtol=2e-14)
        differences['tiled6'] = float((expected - tiled).abs().max())
        result[str(normalized)] = differences
    return result


@torch.inference_mode()
def model_family(module, width, t_hidden, checkpoint):
    torch.manual_seed(2027)
    reference = make_model(module, 'dense', None, width, t_hidden).cuda().eval()
    if checkpoint:
        reference.load_state_dict(torch.load(checkpoint, map_location='cuda', weights_only=True))
    commuted = copy.deepcopy(reference)
    commuted.backbone = CommutedBackbone(commuted.backbone, width)
    tile_widths = (256, 512, 1024) if width > 128 else (32,)
    tiles = {f'tile{size}': TiledFoldedXLinear(reference, size) for size in tile_widths}
    return {'original': reference, 'prior_commuted': commuted.eval(),
            **{name: FoldedXLinear(reference, name) for name in STRATEGIES}, **tiles}


@torch.inference_mode()
def verify_held_out(models, split, batch_size=16):
    x, y = split
    metrics = torch.zeros((len(models), 3), dtype=torch.float64, device='cuda')
    maxima = torch.zeros(len(models), device='cuda')
    names = tuple(models)
    for input_batch, targets in zip(x.split(batch_size), y.split(batch_size)):
        actual_input = input_batch.contiguous()
        expected = models['original'](actual_input)
        for i, name in enumerate(names):
            output = expected if i == 0 else models[name](actual_input)
            error = output - targets
            difference = (output - expected).abs()
            metrics[i, 0] += error.square().sum(dtype=torch.float64)
            metrics[i, 1] += error.abs().sum(dtype=torch.float64)
            metrics[i, 2] += difference.sum(dtype=torch.float64)
            maxima[i] = torch.maximum(maxima[i], difference.max())
    results = (metrics / y.numel()).cpu().tolist()
    report = {name: dict(mse=mse, mae=mae, mean_abs_output_delta=delta, max_abs_output_delta=mx)
              for name, (mse, mae, delta), mx in zip(names, results, maxima.cpu().tolist())}
    for result in report.values():
        assert result['max_abs_output_delta'] < 1e-4, result
        assert abs(result['mse'] - report['original']['mse']) < 1e-6, result
        assert abs(result['mae'] - report['original']['mae']) < 1e-6, result
    return report


@torch.inference_mode()
def sampled_differences(models, windows, strict):
    torch.backends.cuda.matmul.allow_tf32 = not strict
    outputs = models['original'](windows)
    sampled = {}
    for name, model in models.items():
        prediction = model(windows)
        if strict:
            torch.testing.assert_close(prediction, outputs, atol=1e-5, rtol=1e-5)
        difference = (prediction - outputs).abs()
        sampled[name] = dict(max_abs=float(difference.max()), mean_abs=float(difference.mean()))
    return sampled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--repeats', default=41, type=int)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from models import XLinear

    frame = pd.read_csv(args.data)
    data = frame.drop(columns='date').to_numpy(dtype=np.float32)
    assert data.shape == (17544, 862) and np.isfinite(data).all()
    train_end = int(0.7 * len(data))
    test_begin = len(data) - int(0.2 * len(data))
    train = data[:train_end]
    standardized = (data - train.mean(0)) / np.maximum(train.std(0), 1e-10)
    gpu_data = torch.tensor(standardized, device='cuda')
    val = get_windows(gpu_data, train_end, test_begin, True)
    test = get_windows(gpu_data, test_begin, len(data), True)
    inputs = val[0][::97][:16].contiguous()
    assert len(inputs) == 16
    report = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  check_dataset='Traffic 862 sensors, 96 input hours and 96 forecast hours',
                  test_windows=len(test[0]), repeats=args.repeats, old_vs_new={},
                  fp64_cpu_max_abs_differences=verify_cpu(XLinear))
    for width, hidden in ((128, 64), (2048, 400)):
        models = model_family(XLinear, width, hidden, args.checkpoint if width == 128 else None)
        result = dict(weights='trained 2027' if width == 128 else 'initialized, paper model dimensions',
                      macs_per_window=theoretical_macs(862, 96, 96, width, hidden, 64),
                      static_mib={k: weight_bytes(v) / 2**20 for k, v in models.items()})
        print('Verifying width', width, flush=True)
        result['output_delta_fp32'] = sampled_differences(models, inputs, strict=True)
        if width == 128:
            result['full_test_fp32'] = verify_held_out(models, test)
        result['output_delta_tf32'] = sampled_differences(models, inputs, strict=False)
        result['timings_tf32'] = {str(b): benchmark_interleaved(models, inputs[:b], args.repeats)
                                  for b in (1, 4, 16)}
        torch.backends.cuda.matmul.allow_tf32 = False
        result['timings_fp32'] = {str(b): benchmark_interleaved(models, inputs[:b], args.repeats)
                                  for b in (1, 16)}
        report['old_vs_new'][str(width)] = result
        print(width, json.dumps(result), flush=True)
        del models
    args.output.write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
