import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import torch
from torch.nn import functional as F

from benchmark_folded_xlinear import verify_cpu
from fold_xlinear_inference import FoldedXLinear, TiledFoldedXLinear
from traffic_gate_pilot import get_windows, make_model


COUNT_WINDOWS = 3413
CHANNELS = 862
HORIZON = 96


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def train_full_shape(model, split, n_steps):
    """Exercise non-initialized full-size weights without claiming a paper reproduction."""
    model.train()
    x, y = split
    generator = torch.Generator(device=x.device).manual_seed(2027)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
    batch_size = 4
    indices = torch.randperm(len(x), generator=generator, device=x.device)[:n_steps * batch_size]
    assert len(indices) == n_steps * batch_size
    example_losses = {}
    for step, batch in enumerate(indices.split(batch_size), 1):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x[batch]), y[batch])
        loss.backward()
        opt.step()
        if step == 1 or step == n_steps or step % 32 == 0:
            current = float(loss.detach())
            assert torch.isfinite(loss)
            example_losses[str(step)] = current
            print('Full-size smoke training', step, 'MSE', current, flush=True)
    return model.eval(), example_losses


@torch.inference_mode()
def compare_all_windows(model, optimized, split, strict, batch_size=16):
    torch.backends.cuda.matmul.allow_tf32 = not strict
    x, y = split
    methods = {'original': model, **optimized}
    metrics = torch.zeros((len(methods), 4), device=x.device, dtype=torch.float64)
    thresholds = torch.zeros((len(methods), 3), device=x.device, dtype=torch.int64)
    maxima = torch.zeros(len(methods), device=x.device)
    worst_rows = [{} for _ in methods]

    for start in range(0, len(x), batch_size):
        inputs = x[start:start + batch_size].contiguous()
        targets = y[start:start + batch_size]
        baseline = model(inputs)
        tolerance = 1e-5 + 1e-5 * baseline.abs()
        for i, (key, variant) in enumerate(methods.items()):
            estimate = baseline if i == 0 else variant(inputs)
            if estimate.shape != targets.shape:
                raise AssertionError(f'Unexpected forecast shape for {key}: {estimate.shape}')
            residual = estimate - targets
            delta = (estimate - baseline).abs()
            metrics[i, 0].add_(residual.square().sum(dtype=torch.float64))
            metrics[i, 1].add_(residual.abs().sum(dtype=torch.float64))
            metrics[i, 2].add_(delta.sum(dtype=torch.float64))
            metrics[i, 3].add_(delta.square().sum(dtype=torch.float64))
            thresholds[i, 0].add_((delta > tolerance).sum())
            thresholds[i, 1].add_((delta > 1e-3).sum())
            thresholds[i, 2].add_((~estimate.isfinite()).sum())
            max_delta, max_index = delta.flatten().max(dim=0)
            if max_delta > maxima[i]:
                maxima[i] = max_delta
                flattened = int(max_index)
                window, offset = divmod(flattened, HORIZON * CHANNELS)
                hour, sensor = divmod(offset, CHANNELS)
                worst_rows[i] = dict(window=start + window, horizon_hour=hour + 1, sensor_index=sensor,
                                     original=float(baseline[window, hour, sensor]),
                                     rewritten=float(estimate[window, hour, sensor]))

    averages = (metrics / y.numel()).cpu().tolist()
    summary = {}
    for i, name in enumerate(methods):
        mse, mae, mean_delta, mean_squared_delta = averages[i]
        count_outside, count_above_milli, invalid = thresholds[i].tolist()
        assert invalid == 0
        summary[name] = dict(mse=mse, mae=mae, delta_mse=mse - averages[0][0], delta_mae=mae - averages[0][1],
                             mean_abs_prediction_delta=mean_delta, rms_prediction_delta=mean_squared_delta**0.5,
                             max_abs_prediction_delta=float(maxima[i]), count_outside_fp32_tolerance=count_outside,
                             count_abs_prediction_delta_above_1e_3=count_above_milli, worst_output=worst_rows[i])
    return summary


@torch.inference_mode()
def check_single_window(model, variants, x):
    torch.backends.cuda.matmul.allow_tf32 = False
    sample = x[::113][:24]
    report = {}
    for key, variant in variants.items():
        maximum = 0.0
        count_outside = 0
        for window in sample.split(1):
            window = window.contiguous()
            original, revised = model(window), variant(window)
            delta = (original - revised).abs()
            maximum = max(maximum, float(delta.max()))
            count_outside += int((delta > 1e-5 + 1e-5 * original.abs()).sum())
        report[key] = dict(windows=len(sample), max_abs_prediction_delta=maximum,
                           count_outside_fp32_tolerance=count_outside)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--package', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--full-checkpoint', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from data_provider.data_loader import Dataset_Custom
    from models import XLinear

    # Independently use the author's Dataset_Custom instead of reproducing the scaler.
    datasets = {flag: Dataset_Custom(args.data.resolve().parent, flag=flag, size=[96, 48, 96],
                                     features='M', data_path=args.data.name, timeenc=1, freq='h')
                for flag in ('train', 'test')}
    splits = {}
    for flag, data in datasets.items():
        values = torch.tensor(data.data_x, device='cuda', dtype=torch.float32)
        assert values.shape[1] == CHANNELS and values.isfinite().all()
        splits[flag] = get_windows(values, 0, len(values), False)
        assert len(splits[flag][0]) == len(data)
    assert len(splits['test'][0]) == COUNT_WINDOWS
    with ZipFile(args.package) as zf:
        packaged = zf.read('fold_xlinear_inference.py')
    local_source = Path(__file__).with_name('fold_xlinear_inference.py').read_bytes()
    assert packaged == local_source

    report = dict(dataset_sha256=digest(args.data), trained_small_checkpoint_sha256=digest(args.checkpoint),
                  tested_module_sha256=hashlib.sha256(packaged).hexdigest(),
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), normalize='original Dataset_Custom',
                  test_windows=COUNT_WINDOWS, sensors=CHANNELS, horizon=HORIZON,
                  outputs_per_variant=COUNT_WINDOWS * CHANNELS * HORIZON,
                  fp32_pointwise_check=dict(atol=1e-5, rtol=1e-5,
                                            rule='Count every violation on the full test set.'),
                  independent_cpu_fp64=verify_cpu(XLinear), comparisons={})

    for width, t_hidden in ((128, 64), (2048, 400)):
        torch.manual_seed(2027)
        reference = make_model(XLinear, 'dense', None, width, t_hidden).cuda().eval()
        if width == 128:
            reference.load_state_dict(torch.load(args.checkpoint, map_location='cuda', weights_only=True))
            provenance = dict(kind='existing trained Traffic checkpoint', seed=2027, epochs=8)
        else:
            torch.backends.cuda.matmul.allow_tf32 = True
            reference, example_losses = train_full_shape(reference, splits['train'], 128)
            torch.save(reference.state_dict(), args.full_checkpoint)
            provenance = dict(kind='full-shape sanity checkpoint trained on Traffic training windows',
                              seed=2027, updates=128, train_batch=4, example_train_mse=example_losses,
                              checkpoint_sha256=digest(args.full_checkpoint))
        print('Checking all test windows for width', width, flush=True)
        variants = {'split': FoldedXLinear(reference, 'fold_split_matmul'),
                    'tiled': TiledFoldedXLinear(reference, 32 if width == 128 else 256)}
        key = str(width)
        report['comparisons'][key] = dict(weights=provenance)
        for mode, strict in (('strict_fp32', True), ('tf32_allowed', False)):
            results = compare_all_windows(reference, variants, splits['test'], strict)
            report['comparisons'][key][mode] = results
            print(width, mode, json.dumps(results), flush=True)
        report['comparisons'][key]['single_window_fp32'] = check_single_window(reference, variants, splits['test'][0])
        del reference, variants
    args.output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')


if __name__ == '__main__':
    main()
