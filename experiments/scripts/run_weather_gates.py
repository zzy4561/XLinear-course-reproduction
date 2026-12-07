import argparse
import copy
import json
import random
from pathlib import Path
import shlex
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


WORK = Path(__file__).resolve().parent
REPO = WORK / 'XLinear-course-reproduction'
sys.path.insert(0, str(REPO / 'project'))
import controlled
from data_provider.data_loader import Dataset_Custom


def author_settings(horizon):
    script = (REPO / 'script/forcast_exogenous/weather_ms.sh').read_text(encoding='utf8')
    for entry in script.replace('\\\n', ' ').split('python -u run_longExp.py ')[1:]:
        args = shlex.split(entry)
        settings = dict(zip(args[::2], args[1::2]))
        if int(settings['--pred_len']) == horizon:
            return settings
    raise ValueError(f'No Weather MS settings for {horizon} steps')


def model_config(horizon, method, args):
    width = int(args['--t_ff'])
    return SimpleNamespace(seq_len=int(args['--seq_len']), pred_len=horizon,
                           d_model=int(args['--d_model']), enc_in=int(args['--enc_in']),
                           c_ff=int(args['--c_ff']), t_ff=width // 2 if method == 'narrow' else width,
                           usenorm=1, embed_dropout=float(args['--embed_dropout']),
                           head_dropout=float(args['--head_dropout']), t_dropout=float(args['--t_dropout']),
                           c_dropout=float(args['--c_dropout']), features='MS')


def load_splits(config, device):
    splits = {}
    ot_std = None
    for flag in ('train', 'val', 'test'):
        data = Dataset_Custom(WORK, flag=flag, size=[config.seq_len, 48, config.pred_len],
                              features='MS', data_path='weather.csv', timeenc=1, freq='10min')
        assert len(data.data_x.shape) == 2 and data.data_x.shape[1] == config.enc_in
        assert np.isfinite(data.data_x).all()
        seq_len = config.seq_len
        values = torch.tensor(data.data_x, device=device, dtype=torch.float32)
        windows = values.unfold(0, seq_len + config.pred_len, 1).transpose(1, 2)
        splits[flag] = windows[:, :seq_len], windows[:, seq_len:, -1:]
        ot_std = float(data.scaler.scale_[-1])
    return splits, ot_std


def run(splits, ot_std, config, epochs, batch_size, base_lr, seed, method, logger, graph_mode=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = controlled.Model(config)
    if method == 'tied':
        model.backbone.temproal = controlled.TiedTemporalGate(model.backbone.temproal)
    x, y = splits['train']
    device = x.device
    model = model.to(device)
    num_batches = len(x) // batch_size
    rng = torch.Generator(device=device).manual_seed(seed)
    validation_order = torch.randperm(len(splits['val'][0]), device=device, generator=rng)
    learning_rate = base_lr / 25
    lr_tensor = torch.tensor(learning_rate, device=device) if graph_mode else learning_rate
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_tensor, fused=graph_mode, capturable=graph_mode)
    graph = None
    best = float('inf')
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        indices = torch.randperm(len(x), device=device, generator=rng)[:num_batches * batch_size]
        losses = []
        for i, batch in enumerate(indices.split(batch_size)):
            if not graph_mode or (epoch == 1 and i < 3):
                losses.append(controlled.optimizer_step(model, optimizer, x[batch], y[batch]))
                continue
            if graph is None:
                static_x, static_y = x[batch], y[batch]
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_loss = controlled.optimizer_step(model, optimizer, static_x, static_y)
            static_x.copy_(x[batch])
            static_y.copy_(y[batch])
            graph.replay()
            losses.append(static_loss.clone())

        train_mse = torch.stack(losses).mean().item()
        val_mse, val_mae = controlled.evaluate(model, splits['val'], batch_size, validation_order)
        logger(epoch=epoch, train_mse=train_mse, val_mse=val_mse, val_mae=val_mae,
               learning_rate=learning_rate, updates=epoch * num_batches, seconds=time.perf_counter() - start)
        if val_mse <= best:
            best_epoch, best = epoch, val_mse
            checkpoint = copy.deepcopy(model.state_dict())
        learning_rate = base_lr * 0.9 ** max(0, epoch - 3)
        if graph_mode:
            lr_tensor.fill_(learning_rate)
        else:
            optimizer.param_groups[0]['lr'] = learning_rate

    updates = int(next(iter(optimizer.state.values()))['step'].item())
    assert updates == num_batches * epochs
    model.load_state_dict(checkpoint)
    mse, mae = controlled.evaluate(model, splits['test'], batch_size)
    logger(test_mse=mse, test_mae=mae, test_windows=len(splits['test'][0]) // batch_size * batch_size,
           train_windows_available=len(x), batches_per_epoch=num_batches, best_epoch=best_epoch,
           params=sum(p.numel() for p in model.parameters()), seconds=time.perf_counter() - start,
           ot_training_std=ot_std, updates=updates, config=vars(config), epochs=epochs,
           batch_size=batch_size, base_lr=base_lr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--horizons', nargs='+', type=int, default=[96, 336])
    parser.add_argument('--seeds', nargs='+', type=int, default=[2025, 2026, 2027])
    parser.add_argument('--methods', nargs='+', choices=['original', 'tied', 'narrow'],
                        default=['original', 'tied', 'narrow'])
    parser.add_argument('--no-cuda-graph', action='store_true')
    args = parser.parse_args()
    out = WORK / 'weather-gate-runs'
    out.mkdir(exist_ok=True)
    device = torch.device('cuda')

    for horizon in args.horizons:
        author_args = author_settings(horizon)
        epochs = int(author_args['--train_epochs'])
        batch_size = int(author_args['--batch_size'])
        base_lr = float(author_args['--learning_rate'])
        splits, ot_std = load_splits(model_config(horizon, 'original', author_args), device)
        for seed in args.seeds:
            for method in args.methods:
                path = out / f'weather-{horizon}-{method}-{seed}.jsonl'
                if path.exists() and path.stat().st_size:
                    rows = path.read_text(encoding='utf8').splitlines()
                    if 'test_mse' in json.loads(rows[-1]):
                        print(f'Skipping completed {path.name}', flush=True)
                        continue
                print(f'Starting {path.stem}', flush=True)
                config = model_config(horizon, method, author_args)
                with path.open('w', encoding='utf8') as handle:
                    def logger(**record):
                        record = dict(horizon=horizon, seed=seed, method=method,
                                      cuda_graph=not args.no_cuda_graph, **record)
                        line = json.dumps(record, allow_nan=False)
                        print(line, file=handle, flush=True)
                        if record.get('epoch', 0) % 5 == 0:
                            print(line, flush=True)

                    run(splits, ot_std, config, epochs, batch_size, base_lr, seed, method, logger,
                        not args.no_cuda_graph)


if __name__ == '__main__':
    main()
