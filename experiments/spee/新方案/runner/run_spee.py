"""Run frozen XLinear author recipes and matched SPEE comparisons."""

import argparse
from functools import partial
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shlex
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint


WORK = Path(__file__).resolve().parents[1]
ARCHIVE = WORK.parent / 'xian' / 'work'
from fast_repro import all_batches, index_loader
from run import DEFAULTS, FLOAT_OPTIONS, INT_OPTIONS, evaluate, finished_trial, train_step, trial_lock
from epoch_checkpoint import capture_rng, publish_file, read_state, restore_log, restore_rng, run_identity, save_state


SCRIPT_LAYOUTS = {
    'table23': ('forcast_exogenous', '*_ms.sh'),
    'table4': ('multi_forcatsing', '*.sh'),
    'table5': ('pems', '*_ms.sh'),
    'lookback512': ('512_multi', '*_512.sh'),
    'input-length': ('model_input_vary', '*.sh'),
    'ablation': ('ablation', '*.sh'),
}
METHODS = ('original', 'spee', 'spee-mean', 'spee-logstd', 'spee-constant', 'no-exog-norm')
MODELS = ('XLinear', 'XLinear-ES', 'XLinear-GT')
IMPLEMENTATION = 'spee-full-author-sampler-v1'


def author_cases(repo, group, supplemental=None):
    if supplemental is None:
        directory, pattern = SCRIPT_LAYOUTS[group]
        scripts = sorted((repo / 'script' / directory).glob(pattern))
    else:
        scripts = [supplemental]
    for script in scripts:
        source = script.read_text(encoding='utf-8')
        variables = dict(re.findall(r'^(\w+)=(\S+)$', source, re.MULTILINE))
        commands = re.split(r'^python(?:\s+-u)?\s+run_longExp\.py\s+', source, flags=re.MULTILINE)
        for command in commands[1:]:
            expanded = re.sub(r'\$(\w+)', lambda match: variables[match[1]], command.replace('\\\n', ' '))
            tokens = shlex.split(expanded, comments=True)
            options = {}
            for flag, value in zip(tokens[::2], tokens[1::2], strict=True):
                key = flag.removeprefix('--')
                if not flag.startswith('--'):
                    raise ValueError(f'Unexpected argument in {script}: {flag}')
                convert = int if key in INT_OPTIONS else float if key in FLOAT_OPTIONS else str
                options[key] = convert(value)
            config = SimpleNamespace(**{'d_model': 512, 'enc_in': 7, 't_ff': 1, 'c_ff': 1,
                                        **DEFAULTS, **options})
            if config.model not in MODELS or config.features not in ('M', 'MS') or config.lradj != 'type3':
                raise ValueError(f'Unsupported author configuration in {script}: {config}')
            dataset = Path(config.data_path).stem.lower().removeprefix('do_')
            path = script.relative_to(repo) if script.is_relative_to(repo) else script
            yield dataset, config, path.as_posix()


def data_path(config, data_root, pems_root):
    if config.data == 'PEMS':
        return pems_root / config.data_path
    return data_root / Path(config.root_path).relative_to('dataset') / config.data_path


def load_case(path, config, device, data_dict):
    with path.open('rb') as source:
        sha256 = hashlib.file_digest(source, 'sha256').hexdigest()
    splits = {}
    for flag in ('train', 'val', 'test'):
        data = data_dict[config.data](
            path.parent, flag=flag, size=[config.seq_len, config.label_len, config.pred_len],
            features=config.features, data_path=path.name, target=config.target,
            timeenc=int(config.embed == 'timeF'), freq=config.freq,
        )
        if len(data) < config.batch_size or data.data_x.shape[1] != config.enc_in:
            raise ValueError(f'{path}: invalid {flag} shape {data.data_x.shape}, {len(data)} windows')
        if not np.isfinite(data.data_x).all():
            raise ValueError(f'{path}: nonfinite values after author preprocessing in {flag}')
        values = torch.as_tensor(np.ascontiguousarray(data.data_x, dtype=np.float32), device=device)
        target_channels = slice(-1, None) if config.features == 'MS' else slice(None)
        features = values.unfold(0, config.seq_len, 1).transpose(1, 2)[:len(data)]
        targets = values[config.seq_len:, target_channels].unfold(0, config.pred_len, 1).transpose(1, 2)
        sample_x, sample_y, _, _ = data[0]
        torch.testing.assert_close(features[0], torch.as_tensor(sample_x, dtype=torch.float32, device=device))
        torch.testing.assert_close(targets[0], torch.as_tensor(
            sample_y[-config.pred_len:, target_channels], dtype=torch.float32, device=device,
        ))
        splits[flag] = features, targets
    return splits, sha256


class Forecast(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        self.horizon = config.pred_len
        self.channels = slice(-1, None) if config.features == 'MS' else slice(None)

    def forward(self, features):
        return self.model(features)[:, -self.horizon:, self.channels]


def checkpoint_training_layers(model):
    modules = [model.head]
    for name in ('projection', 'en_attention', 'ex_attention', 'temproal', 'cross'):
        module = getattr(model.backbone, name, None)
        if module is not None:
            modules.append(module)
    for module in modules:
        def checkpointed(*inputs, forward=module.forward):
            if torch.is_grad_enabled():
                return checkpoint(forward, *inputs, use_reentrant=False, preserve_rng_state=True)
            return forward(*inputs)
        module.forward = checkpointed


def accumulated_train_step(model, optimizer, split, batch, *, microbatch_size):
    features, targets = split
    optimizer.zero_grad(set_to_none=True)
    batch_loss = features.new_zeros(())
    for indices in batch.split(microbatch_size):
        loss = F.mse_loss(model(features[indices]), targets[indices])
        weighted_loss = loss * (len(indices) / len(batch))
        weighted_loss.backward()
        batch_loss.add_(weighted_loss.detach())
    optimizer.step()
    return batch_loss


@torch.no_grad()
def validate(model, split, batches, microbatch_size=None):
    model.eval()
    x, y = split
    losses = []
    for index in batches:
        prediction = (torch.cat([model(x[part]).cpu() for part in index.split(microbatch_size)])
                      if microbatch_size else model(x[index]).cpu())
        losses.append(F.mse_loss(prediction, y[index].cpu()).item())
    return float(np.average(np.asarray(losses, dtype=np.float32)))


@torch.no_grad()
def multivariate_test(model, split, batches, microbatch_size=None):
    model.eval()
    x, y = split
    means = []
    weights = []
    for batch in batches:
        for index in batch.split(microbatch_size or len(batch)):
            residual = model(x[index]) - y[index]
            means.append(torch.stack((residual.square().mean(), residual.abs().mean())))
            weights.append(len(index))
    scores = torch.stack(means)
    if microbatch_size:
        counts = scores.new_tensor(weights)
        mse, mae = (scores.T @ counts / counts.sum()).tolist()
    else:
        mse, mae = scores.mean(0).tolist()
    return dict(test_mse=mse, test_mae=mae, test_rmse=math.sqrt(mse))


@torch.no_grad()
def save_predictions(path, model, split, batches, selected, microbatch_size=None):
    model.eval()
    x, y = split
    models, observations, history = [], [], []
    batch_size = len(batches[0])
    for batch_number in sorted({int(index) // batch_size for index in selected}):
        batch = batches[batch_number]
        offsets = torch.as_tensor(selected[selected // batch_size == batch_number] % batch_size,
                                  device=x.device)
        predictions = (torch.cat([model(x[part])[:, :, -1] for part in batch.split(microbatch_size)])
                       if microbatch_size else model(x[batch])[:, :, -1])
        models.append(predictions[offsets].cpu().numpy())
        observations.append(y[batch[offsets], :, -1].cpu().numpy())
        history.append(x[batch[offsets], :, -1].cpu().numpy())
    temporary = path.with_suffix('.npz.partial')
    with temporary.open('wb') as output:
        np.savez_compressed(output, test_indices=selected, predictions=np.concatenate(models),
                            targets=np.concatenate(observations), history=np.concatenate(history))
    publish_file(temporary, path)


def completed_artifacts(log_path, args):
    expected = []
    if args.save_checkpoint:
        expected.append((log_path.with_suffix('.checkpoint.pt'), '/data.pkl'))
    if args.save_predictions or args.prediction_indices:
        expected.append((log_path.with_suffix('.predictions.npz'), 'test_indices.npy'))
    try:
        for path, entry in expected:
            with ZipFile(path) as archive:
                if not any(name.endswith(entry) for name in archive.namelist()):
                    return False
    except (OSError, BadZipFile):
        return False
    return True


def loader(split, config, shuffle, seed, protocol):
    if protocol == 'official':
        return index_loader(split, config, shuffle)
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(range(len(split[0])), batch_size=config.batch_size, shuffle=shuffle,
                      drop_last=True, num_workers=0, collate_fn=torch.as_tensor, generator=generator)


def frozen_training_statistics(features):
    """Return per-channel average window statistics fitted on training windows only."""
    total = torch.zeros((features.shape[-1], 2), device=features.device, dtype=torch.float64)
    for raw in features.split(256):
        mean = raw.mean(dim=1)
        std = torch.sqrt(raw.var(dim=1, unbiased=False) + 1e-5)
        total += torch.stack((mean.sum(dim=0, dtype=torch.float64),
                              std.log().sum(dim=0, dtype=torch.float64)), dim=-1)
    return (total / len(features)).to(dtype=features.dtype, device='cpu')


def run_case(method, config, splits, seed, args, model_type, metric, adjust_learning_rate, logger, log_path,
             *, ms_channel_gate=None, recovery=None):
    device = torch.device(args.device)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model_config = SimpleNamespace(**vars(config), spee_mode=method)
    if method == 'spee-constant':
        model_config.spee_constant_stats = frozen_training_statistics(splits['train'][0])
    backbone = model_type(model_config).float()
    if args.activation != 'sigmoid':
        from gates import configure_gates
        configure_gates(backbone, activation=args.activation)
    if args.variate_output_tail:
        from variate_tail import enable_variate_output_tail
        enable_variate_output_tail(backbone)
    if args.split_multivariate_gates:
        from split_multivariate_gates import enable_split_multivariate_gates
        enable_split_multivariate_gates(backbone)
    if ms_channel_gate == 'associative':
        from cross_associative import enable_associative_channel_gate
        enable_associative_channel_gate(backbone)
    elif ms_channel_gate == 'last-channel':
        from cross_target import enable_last_channel_gate
        enable_last_channel_gate(backbone)
    if args.checkpoint_activations:
        checkpoint_training_layers(backbone)
    model = Forecast(backbone, config).to(device)
    train, val, test = [loader(splits[key], config, key != 'test', seed, args.protocol)
                        for key in ('train', 'val', 'test')]
    steps = len(train)
    epochs = min(args.max_epochs or config.train_epochs, config.train_epochs)
    lr = torch.tensor(config.learning_rate, device=device) if args.cuda_graph else config.learning_rate
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=True if args.cuda_graph else None,
                                 capturable=args.cuda_graph)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.learning_rate, steps_per_epoch=steps,
        pct_start=float(getattr(config, 'pct_start', .3)), epochs=config.train_epochs,
    )
    graph = None
    microbatch_size = args.microbatch_size
    step_model = (partial(accumulated_train_step, microbatch_size=microbatch_size)
                  if microbatch_size else train_step)
    best_val, stale = math.inf, 0
    epoch = 0
    started = time.perf_counter()
    training_seconds = validation_seconds = 0.
    previous_seconds = previous_peak = previous_reserve = 0.
    resume_count = 0
    training_finished = False
    loaders = (train, val, test)
    state = recovery[3] if recovery else None
    if state is None:
        logger(event='start', train_windows=len(train.dataset), val_windows=len(val.dataset),
               test_windows=len(test.dataset), train_batches=steps, val_batches=len(val), test_batches=len(test),
               max_epochs=epochs, author_max_epochs=config.train_epochs, author_patience=config.patience,
               batch_size=config.batch_size, args=vars(config), temporal_width=model_config.t_ff,
               optimizer='Adam', adam_betas=optimizer.param_groups[0]['betas'],
               optimizer_variant='fused' if args.cuda_graph else 'author default')
    else:
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        if args.cuda_graph:
            lr.fill_(optimizer.param_groups[0]['lr'])
            optimizer.param_groups[0]['lr'] = lr
        epoch, stale = state['epoch'], state['stale']
        best_epoch, best_val, checkpoint = state['best_epoch'], state['best_val'], state['best_model']
        training_finished = state['training_finished']
        training_seconds, validation_seconds = state['training_seconds'], state['validation_seconds']
        previous_seconds, previous_peak = state['seconds'], state['peak_allocated_mib'] or 0.
        previous_reserve = state['peak_reserved_mib'] or 0.
        resume_count = state['resume_count'] + 1
        if args.cuda_graph and not training_finished:
            # Initialize CUDA libraries before capturing the first post-resume batch.
            model.eval()
            with torch.no_grad():
                model(splits['train'][0][:config.batch_size])
            torch.cuda.synchronize(device)
        restore_rng(state['rng'], device, loaders)
        del state
        print(f'Resuming from epoch {epoch} of {epochs}.', flush=True)

    remaining_epochs = () if training_finished else range(epoch + 1, epochs + 1)
    for epoch in remaining_epochs:
        epoch_start = time.perf_counter()
        model.train()
        losses = torch.empty(steps, device=device)
        for step, batch in enumerate(all_batches(train, device)):
            if not args.cuda_graph or (epoch == 1 and step < 3):
                losses[step].copy_(step_model(model, optimizer, splits['train'], batch))
                continue
            if graph is None:
                static_batch = batch.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_loss = step_model(model, optimizer, splits['train'], static_batch)
            static_batch.copy_(batch)
            graph.replay()
            losses[step].copy_(static_loss)
        train_mse = statistics.mean(losses.tolist())
        elapsed = time.perf_counter() - epoch_start
        training_seconds += elapsed
        validation_start = time.perf_counter()
        val_mse = validate(model, splits['val'], all_batches(val, device), microbatch_size)
        if args.protocol == 'official':
            # Preserve the author DataLoader's epoch-test RNG draw without scoring test checkpoints.
            for _ in test:
                pass
        validation_seconds += time.perf_counter() - validation_start
        if not math.isfinite(train_mse) or not math.isfinite(val_mse):
            raise RuntimeError(f'Nonfinite train or validation loss after epoch {epoch}')
        if val_mse <= best_val:
            best_val, best_epoch, stale = val_mse, epoch, 0
            checkpoint = {name: value.detach().to(device='cpu', copy=True)
                          for name, value in model.state_dict().items()}
        else:
            stale += 1
        logger(event='epoch', epoch=epoch, train_mse=train_mse, val_mse=val_mse,
               learning_rate=float(optimizer.param_groups[0]['lr']), updates=epoch * steps,
               train_epoch_seconds=elapsed, stale_epochs=stale)
        early_stop = args.protocol == 'official' and stale >= config.patience
        if not early_stop:
            adjust_learning_rate(optimizer, scheduler, epoch, config, printout=False)
            if args.cuda_graph:
                lr.fill_(optimizer.param_groups[0]['lr'])
                optimizer.param_groups[0]['lr'] = lr
        if recovery:
            resume_path, identity, history, _ = recovery
            peak = max(previous_peak, torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == 'cuda' else None
            reserve = max(previous_reserve, torch.cuda.max_memory_reserved(device) / 2 ** 20) if device.type == 'cuda' else None
            save_state(resume_path, identity, history, epoch=epoch, stale=stale, best_epoch=best_epoch,
                       best_val=best_val, best_model=checkpoint, model=model.state_dict(),
                       optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                       rng=capture_rng(device, loaders), training_finished=early_stop or epoch == epochs,
                       training_seconds=training_seconds, validation_seconds=validation_seconds,
                       seconds=previous_seconds + time.perf_counter() - started, resume_count=resume_count,
                       peak_allocated_mib=peak, peak_reserved_mib=reserve)
        if early_stop:
            break

    updates = int(next(iter(optimizer.state.values()))['step'].item())
    if updates != epoch * steps:
        raise RuntimeError(f'Unexpected Adam update count: {updates} != {epoch * steps}')
    train_peak = max(previous_peak, torch.cuda.max_memory_allocated(device) / 2 ** 20) if device.type == 'cuda' else None
    reserve_peak = max(previous_reserve, torch.cuda.max_memory_reserved(device) / 2 ** 20) if device.type == 'cuda' else None
    del graph
    model.load_state_dict(checkpoint)
    batches = all_batches(test, device)
    if config.features == 'MS':
        test_parts = (part for batch in batches for part in batch.split(microbatch_size)) if microbatch_size else batches
        scores = evaluate(model, splits['test'], test_parts, metric)
    else:
        scores = multivariate_test(model, splits['test'], batches, microbatch_size)
    if any(scores[key] is None or not math.isfinite(scores[key]) for key in ('test_mse', 'test_mae')):
        raise RuntimeError('Nonfinite test loss')
    experiment_seconds = previous_seconds + time.perf_counter() - started
    artifacts = {}
    if args.save_predictions is not None or args.prediction_indices:
        tested = len(test) * config.batch_size
        if args.prediction_indices:
            selected = np.asarray(sorted(set(args.prediction_indices)), dtype=np.int64)
        else:
            selected = np.linspace(0, tested - 1, min(args.save_predictions, tested), dtype=np.int64)
        if selected[0] < 0 or selected[-1] >= tested:
            raise ValueError(f'Prediction index outside effective test windows [0, {tested})')
        path = log_path.with_suffix('.predictions.npz')
        save_predictions(path, model, splits['test'], batches, selected, microbatch_size)
        artifacts['predictions_file'] = str(path)
    if args.save_checkpoint:
        path = log_path.with_suffix('.checkpoint.pt')
        temporary = path.with_suffix('.pt.tmp')
        torch.save(dict(model_state_dict={name.removeprefix('model.'): value for name, value in checkpoint.items()},
                        config=vars(model_config), seed=seed, method=method, activation=args.activation,
                        best_epoch=best_epoch, best_val_mse=best_val), temporary)
        publish_file(temporary, path)
        artifacts['checkpoint_file'] = str(path)
    logger(event='result', **scores, epochs=epoch, best_epoch=best_epoch, best_val_mse=best_val,
           updates=updates, params=sum(p.numel() for p in model.parameters()),
           seconds=experiment_seconds, train_seconds=training_seconds,
           val_seconds=validation_seconds, peak_allocated_mib=train_peak, resume_count=resume_count,
           peak_reserved_mib=reserve_peak, **artifacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=WORK / 'repository')
    parser.add_argument('--data-root', type=Path, default=ARCHIVE / 'dl12-data/dataset')
    parser.add_argument('--pems-root', type=Path, default=ARCHIVE / 'dl-full-data/PEMS')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--group', nargs='+', choices=SCRIPT_LAYOUTS, default=[])
    parser.add_argument('--recipe', type=Path, help='A supplemental author-format shell recipe')
    parser.add_argument('--datasets', nargs='+', type=str.lower)
    parser.add_argument('--horizons', nargs='+', type=int)
    parser.add_argument('--input-lengths', nargs='+', type=int)
    parser.add_argument('--models', nargs='+', choices=MODELS)
    parser.add_argument('--protocol', choices=['controlled', 'official'], default='official')
    parser.add_argument('--methods', nargs='+', choices=METHODS)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--activation', choices=['sigmoid', 'swish', 'tanh', 'softmax'],
                        default='sigmoid')
    parser.add_argument('--max-epochs', type=int, help='Explicit cap for smoke tests')
    parser.add_argument('--batch-size', type=int, help='Explicit override for a figure protocol')
    parser.add_argument('--microbatch-size', type=int,
                        help='Bound model execution memory with gradient accumulation per author batch')
    parser.add_argument('--checkpoint-activations', action='store_true',
                        help='Recompute gates and projections in backward with the original dropout RNG state')
    gate_memory = parser.add_mutually_exclusive_group()
    gate_memory.add_argument('--variate-output-tail', action='store_true',
                             help='Compute only the VGM decoder outputs read by full multivariate XLinear')
    gate_memory.add_argument('--split-multivariate-gates', action='store_true',
                             help='Split wide gate products and compute only the observed VGM decoder outputs')
    parser.add_argument('--ms-efficient-channel-gate', action='store_true',
                        help='Use an equivalent target-only channel gate for full XLinear MS with Sigmoid')
    predictions = parser.add_mutually_exclusive_group()
    predictions.add_argument('--save-predictions', type=int, metavar='COUNT',
                             help='Save COUNT evenly spaced effective test windows')
    predictions.add_argument('--prediction-indices', nargs='+', type=int, metavar='INDEX',
                             help='Save the chosen zero-based effective test window indices')
    parser.add_argument('--save-checkpoint', action='store_true', help='Save the selected validation-best state')
    parser.add_argument('--resume-epochs', action='store_true',
                        help='Save epoch-boundary training state and resume it on the same GPU')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--cuda-graph', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.max_epochs, args.batch_size, args.save_predictions)):
        parser.error('Epoch, batch and prediction counts must be at least 1.')
    if args.microbatch_size is not None and args.microbatch_size < 1:
        parser.error('Microbatch size must be at least 1.')
    if args.prediction_indices and min(args.prediction_indices) < 0:
        parser.error('Prediction indices must be nonnegative.')
    if args.methods is None:
        args.methods = ['original'] if args.protocol == 'official' else ['original', 'spee']
    if args.seeds is None:
        args.seeds = [2025] if args.protocol == 'official' else [2025, 2026, 2027]
    repo = args.repo.resolve()
    requested_groups = [(group, None) for group in args.group]
    if args.recipe is not None:
        requested_groups.append(('supplemental', args.recipe.resolve()))
    if not requested_groups:
        parser.error('Select at least one --group or a supplemental --recipe.')
    cases = []
    for group, supplemental in requested_groups:
        for dataset, config, script in author_cases(repo, group, supplemental):
            if args.datasets and dataset not in args.datasets:
                continue
            if args.horizons and config.pred_len not in args.horizons:
                continue
            if args.input_lengths and config.seq_len not in args.input_lengths:
                continue
            if args.models and config.model not in args.models:
                continue
            cases.append((group, dataset, config, script))
    if not cases:
        parser.error('No matching author script configurations.')
    if (args.variate_output_tail or args.split_multivariate_gates) and (
        args.activation == 'softmax'
        or any(config.model != 'XLinear' or config.features != 'M' for _, _, config, _ in cases)
    ):
        parser.error('Multivariate gate memory options require full XLinear M with Sigmoid, Swish, or Tanh.')
    if args.ms_efficient_channel_gate and (
        args.activation != 'sigmoid'
        or any(config.model != 'XLinear' or config.features != 'MS' for _, _, config, _ in cases)
    ):
        parser.error('--ms-efficient-channel-gate requires full XLinear MS with Sigmoid.')
    if args.plan:
        for group, dataset, config, script in cases:
            path = data_path(config, args.data_root, args.pems_root)
            print(group, dataset, config.seq_len, config.pred_len, config.features, config.model,
                  config.batch_size, 'ready' if path.is_file() else 'missing', script, sep='\t')
        return
    if not args.output:
        parser.error('--output is required unless --plan is selected.')
    args.output = args.output.resolve()
    if not args.output.is_relative_to(WORK.resolve()):
        parser.error('Results must be written inside the new SPEE workspace.')
    if any(method != 'original' for method in args.methods):
        if any(config.model == 'XLinear-ES' or not config.usenorm for _, _, config, _ in cases):
            parser.error('SPEE requires a normalized forecast with a variate gating path.')
        if 'no-exog-norm' in args.methods and any(
            config.features != 'MS' or config.model != 'XLinear' for _, _, config, _ in cases
        ):
            parser.error('The no-exog-normalization control requires full XLinear MS.')
    if args.cuda_graph is None:
        args.cuda_graph = args.device == 'cuda' and args.microbatch_size is None and not args.checkpoint_activations
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable.')
    if args.cuda_graph and args.device != 'cuda':
        parser.error('--cuda-graph requires CUDA.')
    if args.cuda_graph and args.checkpoint_activations:
        parser.error('--checkpoint-activations needs eager execution to restore the CUDA dropout RNG state.')
    if args.cuda_graph and args.microbatch_size is not None:
        parser.error('--microbatch-size needs eager execution.')
    torch.set_num_threads(args.cpu_threads)
    sys.path.insert(0, str(repo))
    from data_provider.data_factory import data_dict
    from models import XLinear, XLinear_ES, XLinear_GT
    from utils.metrics import metric
    from utils.tools import adjust_learning_rate

    model_types = dict(zip(MODELS, (XLinear.Model, XLinear_ES.Model, XLinear_GT.Model), strict=True))
    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    model_fingerprint = hashlib.sha256()
    for name in ('XLinear.py', 'XLinear_GT.py', 'XLinear_ES.py', 'spee.py'):
        source_path = repo / 'models' / name
        if source_path.exists():
            model_fingerprint.update(source_path.read_bytes())
    model_sha256 = model_fingerprint.hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    hardware = torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU'
    for group, dataset, config, script in cases:
        original_batch_size = config.batch_size
        if args.batch_size is not None:
            config.batch_size = args.batch_size
        ms_channel_gate = None
        if args.ms_efficient_channel_gate:
            ms_channel_gate = 'associative' if config.embed_dropout == 0 else 'last-channel'
        path = data_path(config, args.data_root, args.pems_root)
        splits, sha256 = load_case(path, config, device, data_dict)
        window_layout = {name: [list(values.shape) for values in windows]
                         for name, windows in splits.items()}
        recipe_path = Path(script)
        if not recipe_path.is_absolute():
            recipe_path = repo / recipe_path
        recipe_sha256 = hashlib.sha256(recipe_path.read_bytes()).hexdigest()
        tested = len(splits['test'][0]) // config.batch_size * config.batch_size
        if args.prediction_indices and max(args.prediction_indices) >= tested:
            parser.error(f'{dataset}: prediction index outside effective test windows [0, {tested}).')
        for seed in args.seeds:
            for method in args.methods:
                prefix = f'{group}-{dataset}-l{config.seq_len}-h{config.pred_len}-{config.model}-{config.features}'
                log_path = args.output / f'{prefix}-{args.activation}-{method}-{seed}-{args.protocol}.jsonl'
                common = dict(group=group, dataset=dataset, input_length=config.seq_len, horizon=config.pred_len,
                              features=config.features, model=config.model, activation=args.activation,
                              method=method, seed=seed, protocol=args.protocol, device=args.device,
                              cuda_graph=args.cuda_graph, tf32=False, implementation=IMPLEMENTATION,
                              torch_version=torch.__version__, revision=revision, hardware=hardware,
                              author_script=script, author_batch_size=original_batch_size,
                              recipe_sha256=recipe_sha256, model_sha256=model_sha256,
                              window_layout=window_layout, spee_mode=method,
                              statistics_position='post-embedding-dropout' if method.startswith('spee') else None)
                if args.save_predictions is not None:
                    common['save_predictions'] = args.save_predictions
                if args.prediction_indices:
                    common['prediction_indices'] = args.prediction_indices
                if args.save_checkpoint:
                    common['save_checkpoint'] = True
                if args.microbatch_size is not None:
                    common['microbatch_size'] = args.microbatch_size
                if args.checkpoint_activations:
                    common['checkpoint_activations'] = True
                if ms_channel_gate is not None:
                    common['ms_efficient_channel_gate'] = ms_channel_gate
                if args.variate_output_tail or args.split_multivariate_gates:
                    execution_batch = min(config.batch_size, args.microbatch_size or config.batch_size)
                    half_mib = execution_batch * config.d_model * config.enc_in * 4 / 2 ** 20
                    common.update(variate_decoder_rows=config.enc_in, variate_author_decoder_rows=2 * config.enc_in,
                                  variate_saved_mib_per_output_tensor=half_mib)
                    if args.split_multivariate_gates:
                        common.update(split_multivariate_gates=True, removed_token_repeat_mib=half_mib,
                                      removed_tgm_input_concat_mib=2 * half_mib,
                                      removed_vgm_input_concat_mib=2 * half_mib)
                    else:
                        common['variate_output_tail'] = True
                expected = {**common, 'args': vars(config), 'data_sha256': sha256,
                            'max_epochs': min(args.max_epochs or config.train_epochs, config.train_epochs)}
                with trial_lock(log_path):
                    if finished_trial(log_path, expected):
                        if not args.resume_epochs or completed_artifacts(log_path, args):
                            continue
                        incomplete = log_path.with_name(f'{log_path.name}.missing-artifact-{time.time_ns()}')
                        log_path.replace(incomplete)
                        print(f'Recovering terminal receipt with incomplete artifacts: {incomplete}', flush=True)
                    recovery = None
                    open_mode = 'x'
                    if args.resume_epochs:
                        identity = run_identity(expected)
                        resume_path = log_path.with_suffix('.resume.pt')
                        state = read_state(resume_path, identity)
                        history = list(state['history']) if state else []
                        if log_path.exists() or history:
                            restore_log(log_path, history)
                            open_mode = 'a'
                        recovery = (resume_path, identity, history, state)
                    with log_path.open(open_mode, encoding='utf-8') as log:
                        def logger(**fields):
                            if fields['event'] == 'start':
                                fields.update(data_file=str(path), data_sha256=sha256)
                            row = {**common, **fields}
                            record = json.dumps(row, allow_nan=False)
                            print(record, file=log, flush=True)
                            print(record, flush=True)
                            if recovery and fields['event'] != 'result':
                                recovery[2].append(json.loads(record))
                            if recovery and fields['event'] == 'result':
                                os.fsync(log.fileno())

                        run_case(method, config, splits, seed, args, model_types[config.model],
                                 metric, adjust_learning_rate, logger, log_path, ms_channel_gate=ms_channel_gate,
                                 recovery=recovery)
                        if recovery:
                            recovery[0].unlink(missing_ok=True)
                        if args.checkpoint_activations or ms_channel_gate is not None:
                            gc.collect()
        del splits


if __name__ == '__main__':
    main()
