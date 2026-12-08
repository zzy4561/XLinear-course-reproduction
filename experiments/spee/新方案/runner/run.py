import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from cross_associative import enable_associative_channel_gate
from cross_target import enable_last_channel_gate


DATASETS = (
    'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Weather', 'Electricity', 'Traffic',
    'Crop', '409215', '425012', 'GTD_N', 'GTD_S',
)
METHODS = ('original', 'tied', 'narrow')
# OneCycleLR sets beta1 to max_momentum when initialized. The author only steps
# the scheduler for lradj=TST, so type3 retains this value for the entire run.
ADAM_BETAS = (.95, .999)
DEFAULTS = dict(
    target='OT', label_len=48, freq='h', embed='timeF', usenorm=1, enc_in=7,
    lradj='type3', patience=100, learning_rate=1e-4, embed_dropout=.1,
    t_dropout=0., c_dropout=0., head_dropout=0.,
)
INT_OPTIONS = {'seq_len', 'pred_len', 'enc_in', 'd_model', 't_ff', 'c_ff',
               'label_len', 'usenorm', 'train_epochs', 'batch_size', 'patience'}
FLOAT_OPTIONS = {'embed_dropout', 't_dropout', 'c_dropout', 'head_dropout', 'learning_rate'}


@contextmanager
def trial_lock(path):
    with path.with_suffix('.lock').open('a+b') as lock:
        if sys.platform == 'win32':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def finished_trial(path, expected):
    if not path.exists():
        return False
    lines = path.read_text(encoding='utf-8').splitlines()
    try:
        start = json.loads(lines[0]) if lines else {}
        last = json.loads(lines[-1]) if lines else {}
    except json.JSONDecodeError:
        last = {}
    if last.get('event') == 'result':
        start.setdefault('last_channel_gate', False)
        start.setdefault('associative_channel_gate', False)
        if all(start.get(key) == value for key, value in expected.items()):
            print(f'Already complete: {path}', flush=True)
            return True
        raise ValueError(f'{path} is complete with different settings. Choose another --output.')
    archived = path.with_name(f'{path.name}.incomplete-{time.time_ns()}')
    path.rename(archived)
    print(f'Retrying incomplete run; previous log: {archived}', flush=True)
    return False


def author_configs(repo, dataset):
    path = repo / 'script/forcast_exogenous' / f'{dataset.lower()}_ms.sh'
    script = path.read_text(encoding='utf-8')
    variables = dict(re.findall(r'^(\w+)=(\S+)$', script, re.MULTILINE))
    for command in re.split(r'^python\s+-u\s+run_longExp\.py\s+', script, flags=re.MULTILINE)[1:]:
        expanded = re.sub(r'\$(\w+)', lambda match: variables[match[1]], command.replace('\\\n', ' '))
        tokens = shlex.split(expanded, comments=True)
        options = {}
        for flag, value in zip(tokens[::2], tokens[1::2], strict=True):
            key = flag.removeprefix('--')
            if not flag.startswith('--'):
                raise ValueError(f'Unexpected argument in {path}: {flag}')
            convert = int if key in INT_OPTIONS else float if key in FLOAT_OPTIONS else str
            options[key] = convert(value)
        config = SimpleNamespace(**{**DEFAULTS, **options})
        if config.model != 'XLinear' or config.features != 'MS' or config.lradj != 'type3':
            raise ValueError(f'Unsupported author configuration: {config}')
        yield config


def load_splits(data_root, config, device, data_dict):
    splits = {}
    # root_path in a shell script is relative to the authors' dataset directory.
    data_prefix = Path(config.root_path).relative_to('dataset')
    path = data_root / data_prefix / config.data_path
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open('rb') as source:
        sha256 = hashlib.file_digest(source, 'sha256').hexdigest()
    for flag in ('train', 'val', 'test'):
        data = data_dict[config.data](
            path.parent, flag=flag, size=[config.seq_len, config.label_len, config.pred_len],
            features=config.features, data_path=path.name, target=config.target,
            timeenc=int(config.embed == 'timeF'), freq=config.freq,
        )
        if len(data) < config.batch_size or data.data_x.shape[1] != config.enc_in:
            raise ValueError(f'{path}: invalid {flag} shape {data.data_x.shape}, {len(data)} windows')
        if not np.isfinite(data.data_x).all():
            raise ValueError(f'{path}: nonfinite input or target in {flag}')
        values = torch.as_tensor(data.data_x, dtype=torch.float32, device=device)
        features = values.unfold(0, config.seq_len, 1).transpose(1, 2)[:len(data)]
        targets = values[config.seq_len:, -1:].unfold(0, config.pred_len, 1).transpose(1, 2)
        sample_x, sample_y, _, _ = data[0]
        torch.testing.assert_close(features[0], torch.as_tensor(sample_x, dtype=torch.float32, device=device))
        torch.testing.assert_close(targets[0], torch.as_tensor(
            sample_y[-config.pred_len:, -1:], dtype=torch.float32, device=device,
        ))
        splits[flag] = (features, targets)
    return splits, path, sha256


@torch.no_grad()
def evaluate(model, split, batches, metric=None):
    model.eval()
    features, targets = split
    predictions, observations = [], []
    for batch in batches:
        predictions.append(model(features[batch]))
        observations.append(targets[batch])
    predictions = torch.cat(predictions)
    observations = torch.cat(observations)
    if metric is None:
        return F.mse_loss(predictions, observations).item()
    metric_names = ('mae', 'mse', 'rmse', 'mape', 'mspe', 'rse', 'corr', 'nse', 'kge', 'r2')
    with np.errstate(divide='ignore', invalid='ignore'):
        scores = metric(predictions.cpu().numpy(), observations.cpu().numpy())
    named = dict(zip(metric_names, scores, strict=True))
    return {f'test_{name}': float(named[name]) if math.isfinite(named[name]) else None
            for name in ('mae', 'mse', 'rmse', 'mape', 'nse', 'kge')}


def train_step(model, optimizer, split, batch):
    features, targets = split
    optimizer.zero_grad(set_to_none=True)
    loss = F.mse_loss(model(features[batch]), targets[batch])
    loss.backward()
    optimizer.step()
    return loss.detach()


def run(method, config, splits, seed, args, model_type, tie_type, metric, logger, *,
        last_channel_gate=False, associative_channel_gate=False):
    device = torch.device(args.device)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model_config = SimpleNamespace(**vars(config))
    if method == 'narrow':
        model_config.t_ff //= 2
    model = model_type(model_config)
    if method == 'tied':
        model.backbone.temproal = tie_type(model.backbone.temproal)
    if associative_channel_gate:
        enable_associative_channel_gate(model)
    elif last_channel_gate:
        enable_last_channel_gate(model)
    model = model.to(device)

    batch_size = config.batch_size
    train_count, val_count, test_count = (len(splits[key][0]) for key in ('train', 'val', 'test'))
    train_steps, val_steps, test_steps = (count // batch_size for count in (train_count, val_count, test_count))
    train_rng = torch.Generator(device='cpu').manual_seed(seed)
    val_rng = torch.Generator(device='cpu').manual_seed(seed)
    test_batches = torch.arange(test_steps * batch_size, device=device).split(batch_size)
    n_epochs = min(args.max_epochs or config.train_epochs, config.train_epochs)
    initial_lr = config.learning_rate / 25  # Author's OneCycleLR constructor sets the first LR.
    current_lr = initial_lr
    lr = torch.tensor(initial_lr, device=device) if args.cuda_graph else initial_lr
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=ADAM_BETAS,
                                 fused=args.cuda_graph, capturable=args.cuda_graph)
    best_val = math.inf
    stale_epochs = 0
    graph = None
    start = time.perf_counter()
    train_seconds = 0.
    val_seconds = 0.
    logger(event='start', train_windows=train_count, val_windows=val_count, test_windows=test_count,
           train_batches=train_steps, val_batches=val_steps, test_batches=test_steps,
           max_epochs=n_epochs, author_max_epochs=config.train_epochs, author_patience=config.patience,
           batch_size=batch_size, args=vars(config), temporal_width=model_config.t_ff)

    for epoch in range(1, n_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        shuffled = torch.randperm(train_count, generator=train_rng)[:train_steps * batch_size].to(device)
        loss_by_batch = torch.empty(train_steps, device=device)
        for step, batch in enumerate(shuffled.split(batch_size)):
            if not args.cuda_graph or (epoch == 1 and step < 3):
                loss_by_batch[step].copy_(train_step(model, optimizer, splits['train'], batch))
                continue
            if graph is None:
                static_batch = batch.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_loss = train_step(model, optimizer, splits['train'], static_batch)
            static_batch.copy_(batch)
            graph.replay()
            loss_by_batch[step].copy_(static_loss)
        train_mse = loss_by_batch.mean().item()
        elapsed_training = time.perf_counter() - epoch_start
        train_seconds += elapsed_training
        val_start = time.perf_counter()
        indices = torch.randperm(val_count, generator=val_rng)[:val_steps * batch_size].to(device)
        val_mse = evaluate(model, splits['val'], indices.split(batch_size))
        val_seconds += time.perf_counter() - val_start
        if not math.isfinite(train_mse) or not math.isfinite(val_mse):
            raise RuntimeError(f'Nonfinite train or validation loss after epoch {epoch}')
        if val_mse <= best_val:
            best_val, best_epoch, stale_epochs = val_mse, epoch, 0
            checkpoint = {name: parameter.detach().to(device='cpu', copy=True)
                          for name, parameter in model.state_dict().items()}
        else:
            stale_epochs += 1
        logger(event='epoch', epoch=epoch, train_mse=train_mse, val_mse=val_mse, learning_rate=current_lr,
               updates=epoch * train_steps, train_epoch_seconds=elapsed_training, stale_epochs=stale_epochs)
        if args.protocol == 'official' and stale_epochs >= config.patience:
            break
        current_lr = config.learning_rate * .9 ** max(0, epoch - 3)
        if args.cuda_graph:
            lr.fill_(current_lr)
        else:
            optimizer.param_groups[0]['lr'] = current_lr

    updates = int(next(iter(optimizer.state.values()))['step'].item())
    if updates != epoch * train_steps:
        raise RuntimeError(f'Unexpected Adam update count: {updates} != {epoch * train_steps}')
    peak_mib = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == 'cuda' else None
    del graph
    model.load_state_dict(checkpoint)
    scores = evaluate(model, splits['test'], test_batches, metric)
    if scores['test_mse'] is None or scores['test_mae'] is None:
        raise RuntimeError('Nonfinite test loss')
    logger(event='result', **scores, epochs=epoch, best_epoch=best_epoch, best_val_mse=best_val,
           updates=updates, params=sum(p.numel() for p in model.parameters()),
           seconds=time.perf_counter() - start, train_seconds=train_seconds, val_seconds=val_seconds,
           peak_allocated_mib=peak_mib)


def main():
    parser = argparse.ArgumentParser(description='Train paired XLinear temporal-gate comparisons.')
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1] / 'github-submit')
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    parser.add_argument('--methods', nargs='+', choices=METHODS)
    parser.add_argument('--seeds', type=int, nargs='+', default=[2025, 2026, 2027])
    parser.add_argument('--horizon', default='first',
                        help='first, remaining, all, or a specific author-script horizon')
    parser.add_argument('--protocol', choices=['controlled', 'official'], default='controlled')
    parser.add_argument('--max-epochs', type=int, help='Explicit cap for smoke experiments')
    parser.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    parser.add_argument('--cuda-graph', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--tf32', action='store_true')
    parser.add_argument('--last-channel-gate', action='store_true',
                        help='Calculate only the used cross-gate output on Electricity and Traffic')
    parser.add_argument('--associative-channel-gate', action='store_true',
                        help='Contract Electricity covariates before the projection')
    parser.add_argument('--cpu-threads', type=int, default=4)
    args = parser.parse_args()
    if args.methods is None:
        args.methods = ['original'] if args.protocol == 'official' else METHODS
    if args.max_epochs is not None and args.max_epochs < 1:
        parser.error('--max-epochs must be at least 1.')
    if args.cuda_graph is None:
        args.cuda_graph = args.device == 'cuda'
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable.')
    if args.cuda_graph and args.device != 'cuda':
        parser.error('--cuda-graph requires CUDA.')
    torch.set_num_threads(args.cpu_threads)
    repo = args.repo.resolve()
    sys.path[:0] = [str(repo), str(repo / 'project')]
    from controlled import TiedTemporalGate
    from data_provider.data_factory import data_dict
    from models.XLinear import Model
    from utils.metrics import metric

    revision = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    for dataset in args.datasets:
        associative_channel_gate = args.associative_channel_gate and dataset == 'Electricity'
        last_channel_gate = (args.last_channel_gate and dataset in ('Electricity', 'Traffic')
                             and not associative_channel_gate)
        configs = list(author_configs(repo, dataset))
        if args.horizon == 'first':
            configs = configs[:1]
        elif args.horizon == 'remaining':
            configs = configs[1:]
        elif args.horizon != 'all':
            configs = [config for config in configs if str(config.pred_len) == args.horizon]
        if not configs:
            parser.error(f'No author config for {dataset} and horizon {args.horizon}')
        for config in configs:
            splits, data_path, sha256 = load_splits(args.data_root, config, device, data_dict)
            for seed in args.seeds:
                for method in args.methods:
                    path = args.output / f'{dataset}-h{config.pred_len}-{method}-{seed}-{args.protocol}.jsonl'
                    common = dict(dataset=dataset, horizon=config.pred_len, method=method, seed=seed,
                                  protocol=args.protocol, device=args.device, cuda_graph=args.cuda_graph,
                                  tf32=args.tf32, torch_version=torch.__version__, revision=revision,
                                  optimizer='Adam', adam_betas=list(ADAM_BETAS),
                                  last_channel_gate=last_channel_gate,
                                  associative_channel_gate=associative_channel_gate)
                    expected = {**common, 'args': vars(config), 'data_sha256': sha256,
                                'max_epochs': min(args.max_epochs or config.train_epochs, config.train_epochs)}
                    with trial_lock(path):
                        if finished_trial(path, expected):
                            continue
                        with path.open('x', encoding='utf-8') as log:
                            def logger(**fields):
                                if fields['event'] == 'start':
                                    fields.update(data_file=str(data_path), data_sha256=sha256)
                                record = json.dumps({**common, **fields}, allow_nan=False)
                                print(record, file=log, flush=True)
                                print(record, flush=True)

                            run(method, config, splits, seed, args, Model, TiedTemporalGate, metric, logger,
                            last_channel_gate=last_channel_gate,
                            associative_channel_gate=associative_channel_gate)
            del splits


if __name__ == '__main__':
    main()
