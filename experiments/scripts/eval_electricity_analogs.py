import argparse
import hashlib
import json

import torch

from train_electricity_analogs import (
    BATCH, DAY, DAYS, EPOCHS, H, LOOK, LR, RIDGE, RUN, SHA, Replay,
    apply, base, build, checkpoint, design, load,
)

HISTORIES = (96, 192)


def inputs(frames, history):
    return frames[:, LOOK-history:LOOK].contiguous()


def by_day(values):
    return values.unflatten(1, (DAYS, DAY)).transpose(0, 1).flatten(1, 3)


def prior_week(analogs, issue):
    ahead = analogs.hours[issue, None] + analogs.forecast_offsets
    index, legal = analogs.known(ahead - 168, issue)
    return torch.where(legal[..., None], analogs.series[index], analogs.table[(ahead + 72) % 168])


def fitted_blend(base_prediction, previous_week, day_weights):
    return torch.lerp(base_prediction, previous_week, day_weights.repeat_interleave(DAY)[None, :, None])


def fit(models, frames, issues, analogs):
    gram = torch.zeros((len(models), DAYS, 6, 6), device='cuda', dtype=torch.float64)
    rhs = torch.zeros_like(gram[..., :1])
    blend_sums = torch.zeros((len(models), 2, DAYS), device='cuda', dtype=torch.float64)
    for batch, issue in zip(frames.split(BATCH), issues.split(BATCH)):
        weekly = prior_week(analogs, issue)
        signals = analogs.prepare(issue, 'weekly')
        for i, (history, model) in enumerate(models.items()):
            prediction = model(inputs(batch, history))
            residual = by_day(batch[:, LOOK:] - prediction)
            delta = by_day(weekly - prediction)
            blend_sums[i, 0].add_((delta * residual).sum(1, dtype=torch.float64))
            blend_sums[i, 1].add_(delta.square().sum(1, dtype=torch.float64))
            matrix = by_day(design(prediction, signals))
            gram[i].add_(matrix.mT @ matrix)
            rhs[i].add_(matrix.mT @ residual.unsqueeze(-1))
    count = len(frames) * DAY * frames.shape[-1]
    ridge = RIDGE * torch.eye(6, dtype=torch.float64, device='cuda')
    penalized = gram / count + ridge
    rhs = rhs / count
    contextual = torch.linalg.solve(penalized, rhs).squeeze(-1).float()
    recent_calendar = torch.linalg.solve(penalized[..., :4, :4], rhs[..., :4, :]).squeeze(-1).float()
    blend = (blend_sums[:, 0] / blend_sums[:, 1]).clamp(0, 1).float()
    return {history: dict(blend=blend[i], contextual=contextual[i], recent_calendar=recent_calendar[i])
            for i, history in enumerate(models)}


def score(models, frames, issues, analogs, coefficients):
    names = ['previous_week_only']
    for history in models:
        names.extend(f'{kind}_{history}' for kind in ('xlinear', 'blend', 'contextual', 'recent_calendar'))
    totals = torch.zeros(len(names), 2, DAYS, device='cuda', dtype=torch.float64)
    for batch, issue in zip(frames.split(BATCH), issues.split(BATCH)):
        weekly = prior_week(analogs, issue)
        signals = analogs.prepare(issue, 'weekly')
        predictions = [weekly]
        for history, model in models.items():
            prediction = model(inputs(batch, history))
            weights = coefficients[history]
            predictions.extend((prediction, fitted_blend(prediction, weekly, weights['blend']),
                                apply(prediction, signals, weights['contextual']),
                                apply(prediction, signals[:3], weights['recent_calendar'])))
        for i, prediction in enumerate(predictions):
            error = by_day(prediction - batch[:, LOOK:])
            totals[i, 0].add_(error.square().sum(1, dtype=torch.float64))
            totals[i, 1].add_(error.abs().sum(1, dtype=torch.float64))
    means = totals / (len(frames) * DAY * frames.shape[-1])
    return {name: dict(mse=mse, mae=mae, mse_by_day=mse_day, mae_by_day=mae_day)
            for name, (mse, mae), (mse_day, mae_day) in zip(names, means.mean(-1).tolist(), means.tolist())}


def expansion_checks(validation):
    base96 = validation['xlinear_96']
    context = validation['contextual_96']
    return dict(improved_over_base=(context['mse'] < base96['mse'] and context['mae'] < base96['mae']),
                improved_over_blend=(context['mse'] <= .995 * validation['blend_96']['mse']
                                     and context['mae'] <= validation['blend_96']['mae']),
                improved_over_xlinear192=(context['mse'] <= .995 * validation['xlinear_192']['mse']
                                          and context['mae'] <= validation['xlinear_192']['mae']))


def benchmark(networks, frames, issues, analogs, coefficients):
    results = {}
    for size in (1, 16):
        selected, other = frames[::23][:size], frames[1::23][:size]
        issue, other_issue = issues[::23][:size].contiguous(), issues[1::23][:size].contiguous()
        models = {h: base.FoldedXLinear(net) if size == 1 else base.TiledFoldedXLinear(net, 256)
                  for h, net in networks.items()}
        trials = {}
        for history, model in models.items():
            blend = coefficients[history]['blend']
            context = coefficients[history]['contextual']
            calendar = coefficients[history]['recent_calendar']
            paths = dict(
                xlinear=lambda x, _, model=model: model(x),
                blend=lambda x, t, model=model, w=blend: fitted_blend(model(x), prior_week(analogs, t), w),
                contextual=lambda x, t, model=model, w=context: apply(model(x), analogs.prepare(t, 'weekly'), w),
                recent_calendar=lambda x, t, model=model, w=calendar: apply(model(x), analogs.prepare(t, 'common'), w),
            )
            x = inputs(selected, history)
            other_x = inputs(other, history)
            for name, call in paths.items():
                clock = None if name == 'xlinear' else issue
                graph = Replay(call, x, clock)
                torch.testing.assert_close(graph(other_x, other_issue), call(other_x, other_issue), rtol=1e-5, atol=1e-6)
                trials[f'{name}_{history}_eager'] = lambda _, call=call, sample=x: call(sample, issue)
                trials[f'{name}_{history}_graph'] = lambda _, replay=graph, sample=x: replay(sample, issue)
        results[str(size)] = base.benchmark(trials, inputs(selected, 96), 41)
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=2025)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    frames, issues, analogs, rows = load()
    cut = len(issues['val']) * 2 // 3
    hold = cut + H - 1
    assert (issues['val'][cut-1] + H < issues['val'][hold] + 1).item()
    weekly_start = LOOK - 168
    for split in ('val', 'test'):
        for frame, issue in zip(frames[split].split(BATCH), issues[split].split(BATCH)):
            assert torch.equal(prior_week(analogs, issue), frame[:, weekly_start:weekly_start + H])
    networks, models, provenance = {}, {}, {}
    for history in HISTORIES:
        path = checkpoint(args.seed, history)
        log = [json.loads(line) for line in path.with_suffix('.jsonl').read_text().splitlines()]
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        assert log[-1]['sha256'] == sha and log[-1]['steps'] == EPOCHS * (len(frames['train']) // BATCH)
        state = torch.load(path, weights_only=True, map_location='cpu')
        assert (state['seed'], state['history']) == (args.seed, history)
        network = build(args.seed, history).eval()
        network.load_state_dict(state['model'])
        folded = base.TiledFoldedXLinear(network, 256)
        reference = inputs(frames['val'][hold::23][:BATCH], history)
        original, optimized = network(reference), folded(reference)
        torch.testing.assert_close(optimized, original, rtol=1e-4, atol=5e-5)
        networks[history], models[history] = network, folded
        provenance[history] = dict(epoch=state['epoch'], sha256=sha, training_log=log,
                                   parameters=sum(p.numel() for p in network.parameters()),
                                   precision_check_max_abs=(optimized - original).abs().max().item())
    weights = fit(models, frames['val'][:cut], issues['val'][:cut], analogs)
    print('FIT COMPLETE', flush=True)
    validation = score(models, frames['val'][hold:], issues['val'][hold:], analogs, weights)
    checks = expansion_checks(validation)
    print('VALIDATION', json.dumps(dict(metrics=validation, checks=checks)), flush=True)
    test = score(models, frames['test'], issues['test'], analogs, weights)
    print('TEST', json.dumps(test), flush=True)
    timing = benchmark(networks, frames['val'][hold:], issues['val'][hold:], analogs, weights)
    print('TIMING', json.dumps(timing), flush=True)
    results = dict(seed=args.seed, dataset='THUML Time-Series-Library Electricity', dataset_sha256=SHA,
                   device=torch.cuda.get_device_name(), torch_version=torch.__version__, prediction_steps=H,
                   channels=frames['train'].shape[-1], timestamp_split_rows=rows,
                   windows={part: len(batch) for part, batch in frames.items()},
                   calibration_fit_windows=cut, calibration_embargo_windows=hold-cut,
                   calibration_validation_windows=len(issues['val'])-hold,
                   training=dict(epochs=EPOCHS, batch=BATCH, lr=LR, precision='BF16 AMP'),
                   evaluation_precision='FP32, CUDA TF32 disabled; standardized using training data',
                   checkpoint_selection='minimum base XLinear MSE on full validation; fixed epochs; calibration holdout excluded from the calibration fit',
                   checkpoints=provenance, validation=validation, test=test, checks=checks,
                   expansion_gate_passed=all(checks.values()),
                   coefficients={history: {name: coef.tolist() for name, coef in methods.items()}
                                 for history, methods in weights.items()},
                   timing=timing, timing_repeats=41,
                   timing_scope='synchronized in-memory GPU calls; eager uses existing inputs, graph includes input and issue copies if needed and output clone; excludes I/O and graph construction; peak extra memory is relative to already allocated model and graph storage')
    path = RUN / f'seed-{args.seed}-results.json'
    path.write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    main()
