import math
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'dl12-training'))
import run as matrix


IMPLEMENTATION = 'author-sampler-gather-v1'


def index_loader(split, config, shuffle):
    return DataLoader(range(len(split[0])), batch_size=config.batch_size,
                      shuffle=shuffle, drop_last=True, num_workers=0,
                      collate_fn=torch.as_tensor)


def all_batches(loader, device):
    # DataLoader draws its base seed on iteration. RandomSampler draws its own
    # seed at the first batch, so collecting indices does not advance dropout RNG.
    return torch.stack(list(loader)).to(device).unbind()


def contiguous_input_windows(splits, seq_len):
    # Pandas can return column-major arrays. The author stacks windows into
    # row-major batches; arranging the source rows once matches that layout.
    batches = {}
    for key, (x, y) in splits.items():
        if not x[0].is_contiguous():
            rows = torch.cat((x[0, :-1], x[:, -1])).contiguous()
            x = rows.unfold(0, seq_len, 1).transpose(1, 2)
        batches[key] = (x, y)
    return batches


@torch.no_grad()
def validation_loss(model, split, batches):
    model.eval()
    x, y = split
    outputs = torch.stack([model(x[index]) for index in batches]).cpu()
    labels = torch.stack([y[index] for index in batches]).cpu()
    # Exp_Main.vali averages independently reduced CPU batch losses.
    return float(np.average([F.mse_loss(pred, true) for pred, true in zip(outputs, labels, strict=True)]))


def run(method, config, splits, seed, args, model_type, tie_type, metric, logger, *,
        last_channel_gate=False, associative_channel_gate=False):
    from utils.tools import adjust_learning_rate

    device = torch.device(args.device)
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = args.tf32
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    model_config = SimpleNamespace(**vars(config))
    if method == 'narrow':
        model_config.t_ff //= 2
    model = model_type(model_config).float()
    if method == 'tied':
        model.backbone.temproal = tie_type(model.backbone.temproal)
    if associative_channel_gate:
        matrix.enable_associative_channel_gate(model)
    elif last_channel_gate:
        matrix.enable_last_channel_gate(model)
    model = model.to(device)
    splits = contiguous_input_windows(splits, config.seq_len)

    train, val, test = [index_loader(splits[key], config, key != 'test')
                        for key in ('train', 'val', 'test')]
    steps = len(train)
    epochs = min(args.max_epochs or config.train_epochs, config.train_epochs)
    lr = torch.tensor(config.learning_rate, device=device) if args.cuda_graph else config.learning_rate
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, fused=True if args.cuda_graph else None,
                                 capturable=args.cuda_graph)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.learning_rate, steps_per_epoch=steps,
        pct_start=getattr(config, 'pct_start', 0.3), epochs=config.train_epochs,
    )
    best_val = math.inf
    stale = 0
    graph = None
    start = time.perf_counter()
    train_time = val_time = 0.
    logger(event='start', implementation=IMPLEMENTATION,
           train_windows=len(train.dataset), val_windows=len(val.dataset), test_windows=len(test.dataset),
           train_batches=steps, val_batches=len(val), test_batches=len(test),
           max_epochs=epochs, author_max_epochs=config.train_epochs, author_patience=config.patience,
           batch_size=config.batch_size, args=vars(config), temporal_width=model_config.t_ff,
           optimizer_variant='fused' if args.cuda_graph else 'author default',
           adam_betas=optimizer.param_groups[0]['betas'],
           train_batch_rng='author DataLoader/RandomSampler using default Torch CPU generator',
           epoch_test_forward=False)

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        losses = torch.empty(steps, device=device)
        for step, batch in enumerate(all_batches(train, device)):
            if not args.cuda_graph or (epoch == 1 and step < 3):
                losses[step].copy_(matrix.train_step(model, optimizer, splits['train'], batch))
                continue
            if graph is None:
                static_batch = batch.clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    static_loss = matrix.train_step(model, optimizer, splits['train'], static_batch)
            static_batch.copy_(batch)
            graph.replay()
            losses[step].copy_(static_loss)
        train_mse = float(np.average(losses.cpu().numpy().astype(np.float64)))
        train_epoch = time.perf_counter() - epoch_start
        train_time += train_epoch
        validation_start = time.perf_counter()
        val_mse = validation_loss(model, splits['val'], all_batches(val, device))
        # Eval disables dropout. Iterating the test loader preserves its base-seed
        # draw without computing test predictions on an unselected checkpoint.
        for _ in test:
            pass
        val_time += time.perf_counter() - validation_start
        if not math.isfinite(train_mse) or not math.isfinite(val_mse):
            raise RuntimeError(f'Nonfinite train or validation loss after epoch {epoch}')
        if val_mse <= best_val:
            best_val, best_epoch, stale = val_mse, epoch, 0
            checkpoint = {name: param.detach().to(device='cpu', copy=True)
                          for name, param in model.state_dict().items()}
        else:
            stale += 1
        logger(event='epoch', epoch=epoch, train_mse=train_mse, val_mse=val_mse,
               learning_rate=float(optimizer.param_groups[0]['lr']), updates=epoch * steps,
               train_epoch_seconds=train_epoch, stale_epochs=stale)
        if args.protocol == 'official' and stale >= config.patience:
            break
        adjust_learning_rate(optimizer, scheduler, epoch, config, printout=False)
        if args.cuda_graph:
            lr.fill_(optimizer.param_groups[0]['lr'])
            optimizer.param_groups[0]['lr'] = lr

    updates = int(next(iter(optimizer.state.values()))['step'].item())
    if updates != epoch * steps:
        raise RuntimeError(f'Unexpected Adam update count: {updates} != {epoch * steps}')
    peak_mib = torch.cuda.max_memory_allocated(device) / 2 ** 20 if device.type == 'cuda' else None
    del graph
    model.load_state_dict(checkpoint)
    scores = matrix.evaluate(model, splits['test'], all_batches(test, device), metric)
    if scores['test_mse'] is None or scores['test_mae'] is None:
        raise RuntimeError('Nonfinite test loss')
    logger(event='result', implementation=IMPLEMENTATION, **scores, epochs=epoch, best_epoch=best_epoch,
           best_val_mse=best_val, updates=updates, params=sum(p.numel() for p in model.parameters()),
           seconds=time.perf_counter() - start, train_seconds=train_time, val_seconds=val_time,
           peak_allocated_mib=peak_mib)
    return model


if __name__ == '__main__':
    finished_trial = matrix.finished_trial
    matrix.finished_trial = lambda path, expected: finished_trial(path, {**expected, 'implementation': IMPLEMENTATION})
    matrix.run = run
    matrix.main()
