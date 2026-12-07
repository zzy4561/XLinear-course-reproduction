import hashlib
import json

import torch

from run_traffic_336_train import RUN, CHECKPOINT, SEED, HORIZON, DATA, base, make_model

BLOCK = 24
DAYS = HORIZON // BLOCK
REPEATS = 41


def day_metrics(prediction, target):
    error = (prediction.float() - target).reshape(len(target), DAYS, BLOCK, base.CHANNELS)
    mse_sum = error.square().sum(dim=(0, 2, 3), dtype=torch.float64)
    mae_sum = error.abs().sum(dim=(0, 2, 3), dtype=torch.float64)
    return torch.stack((mse_sum, mae_sum), dim=1)


@torch.inference_mode()
def evaluate(models, split, dtype):
    x, y = split
    names = list(models)
    measures = len(names)
    days = torch.zeros(measures, DAYS, 2, device='cuda', dtype=torch.float64)
    paired = torch.zeros(measures, 4, device='cuda', dtype=torch.float64)
    observed = {}
    sample = x[::99][:32].contiguous()
    with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
        for x_batch, target in zip(x.split(base.BATCH), y.split(base.BATCH)):
            batch = x_batch.contiguous()
            reference = models['original'](batch)
            for i, (name, model) in enumerate(models.items()):
                prediction = reference if name == 'original' else model(batch)
                assert prediction.shape == target.shape
                observed[name] = str(prediction.dtype)
                day_sum = day_metrics(prediction, target)
                days[i].add_(day_sum)
                abs_delta = (prediction.float() - reference).abs()
                paired[i, 0].add_(abs_delta.sum(dtype=torch.float64))
                paired[i, 1] = torch.maximum(paired[i, 1], abs_delta.max())
                paired[i, 2].add_((~prediction.isfinite()).sum())
                paired[i, 3].add_((abs_delta > 1e-5 + 1e-5 * reference.abs()).sum())
        original_sample = torch.cat([models['original'](b) for b in sample.split(base.BATCH)])
        sample_p99 = {
            name: (torch.cat([model(b) for b in sample.split(base.BATCH)]).float() - original_sample)
            .abs().flatten().quantile(0.99).item()
            for name, model in models.items() if name != 'original'
        }
    days /= len(x) * BLOCK * base.CHANNELS
    report = {}
    for i, name in enumerate(names):
        row = days[i]
        late = row[7:].mean(dim=0).tolist()
        early = row[:7].mean(dim=0).tolist()
        mse, mae = row.mean(dim=0).tolist()
        dmse, dmae = (row - days[0]).mean(dim=0).tolist()
        absolute_sum, maximum, nonfinite, above = paired[i].tolist()
        assert nonfinite == 0
        report[name] = dict(output_dtype=observed[name], mse=mse, mae=mae, delta_mse=dmse, delta_mae=dmae,
                            mean_abs_prediction_delta=absolute_sum / y.numel(), max_abs_prediction_delta=maximum,
                            sample_p99_abs_prediction_delta=sample_p99.get(name, 0.0),
                            nonfinite_count=int(nonfinite), above_fp32_comparison_tolerance=int(above),
                            week_1=dict(mse=early[0], mae=early[1]), week_2=dict(mse=late[0], mae=late[1]),
                            days=[dict(day=j, mse=m, mae=a) for j, (m, a) in enumerate(row.tolist(), 1)])
    return report


@torch.inference_mode()
def seasonal_baseline(test):
    x, y = test
    total = torch.zeros(DAYS, 2, dtype=torch.float64, device='cuda')
    for batch, target in zip(x.split(base.BATCH), y.split(base.BATCH)):
        prediction = batch[:, -BLOCK:].repeat(1, DAYS, 1)
        total += day_metrics(prediction, target)
    row = total / (len(x) * BLOCK * base.CHANNELS)
    mse, mae = row.mean(dim=0).tolist()
    return dict(method='repeat the final 24 input hours for each of the 14 forecast days',
                mse=mse, mae=mae, days=[dict(day=j, mse=m, mae=a) for j, (m, a) in enumerate(row.tolist(), 1)])


def run():
    torch.backends.cuda.matmul.allow_tf32 = False
    history = [json.loads(line) for line in (RUN / 'seed-2028.jsonl').read_text(encoding='utf-8').splitlines()]
    assert history[-1]['event'] == 'checkpoint_identity'
    digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    assert digest == history[-1]['sha256']
    protocol = json.loads((RUN / 'protocol.json').read_text(encoding='utf-8'))
    splits = base.read_splits(DATA)
    model = make_model().eval()
    state = torch.load(CHECKPOINT, weights_only=True, map_location='cpu')
    assert state['seed'] == SEED
    model.load_state_dict(state['model'])
    models = {'original': model, 'split': base.FoldedXLinear(model, 'fold_split_matmul'),
              'tiled256': base.TiledFoldedXLinear(model, 256)}
    sample = splits['val'][0][::89][:16].contiguous()
    comparisons = {}
    for key, dtype in [('fp32', torch.float32), ('fp16', torch.float16), ('bf16', torch.bfloat16)]:
        summary = evaluate(models, splits['test'], dtype)
        with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
            times = {str(batch): base.benchmark(models, sample[:batch], REPEATS) for batch in (1, 16)}
        comparisons[key] = dict(accuracy=summary, timing=times)
        print(key, json.dumps({name: {k: row[k] for k in ('mse', 'mae', 'max_abs_prediction_delta')}
                               for name, row in summary.items()}), flush=True)
    baseline = seasonal_baseline(splits['test'])
    result = dict(protocol=protocol, training_log=history, checkpoint_sha256=digest,
                  selected_epoch=state['epoch'], inference_tf32=False, timing_repeats=REPEATS,
                  outputs_per_variant=splits['test'][1].numel(), seasonal_baseline=baseline,
                  comparisons=comparisons)
    (RUN / 'results.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    run()
