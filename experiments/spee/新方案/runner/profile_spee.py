"""Measure the original and SPEE Figure 1, 4 and 8 workloads on one GPU."""

import argparse
import json
from math import isfinite
import os
import random
import sys
from time import perf_counter
from types import SimpleNamespace

from campaign import PROJECT, REPO, WORKSPACE, current_model_digest, data_digest, gpu_lock, load_manifest, stamp


OUTPUT = PROJECT / 'results' / 'profiles'
SCOPE = 'FP32 eager, DataLoader iteration, host-to-device copy and one Adam training update; no validation'


def receipt_path(case):
    return OUTPUT / (f"figure{case['figure']}-{case['dataset']}-l{case['lookback']}"
                     f"-h{case['horizon']}-b{case['batch']}-{case['method']}.json")


def setup_for(case, manifest):
    item = 'Table 2' if case['figure'] == 1 else 'Table 4'
    return next(setup for setup in manifest['scenarios'].values()
                if setup['item'] == item and setup['dataset'] == case['dataset'] and setup['activation'] == 'sigmoid'
                and setup['lookback'] == 96 and setup['horizon'] == case['horizon'])


def valid_receipt(path, expected):
    try:
        payload = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    return (isinstance(payload, dict) and payload.get('event') == 'result'
            and all(payload.get(name) == value for name, value in expected.items())
            and all(type(payload.get(name)) in (float, int) and isfinite(payload[name]) and payload[name] > 0
                    for name in ('training_ms_per_iter', 'peak_allocated_gb', 'peak_reserved_gb')))


def profile(case, setup, model_type, data_provider, torch, np):
    random.seed(case['seed'])
    np.random.seed(case['seed'])
    torch.manual_seed(case['seed'])
    device = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = False
    data_file = WORKSPACE / setup['data_path']
    if data_digest(data_file) != setup['data_sha256']:
        raise ValueError(f'Data changed since the freeze: {data_file}')
    config = SimpleNamespace(**{**setup['args'], 'seq_len': case['lookback'], 'batch_size': case['batch'],
                               'spee_mode': case['method'], 'num_workers': 0,
                               'root_path': data_file.parent, 'data_path': data_file.name})
    model = model_type(config).float().to(device).train()
    _, loader = data_provider(config, 'train')
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.learning_rate, steps_per_epoch=len(loader),
        pct_start=0.3, epochs=config.train_epochs,
    )
    warmup, steps = case['warmup'], case['iterations']
    if len(loader) < warmup + steps:
        raise ValueError('The frozen profile needs more training batches than one epoch provides')
    batches = iter(loader)
    for step in range(warmup + steps):
        if step == warmup:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            started = perf_counter()
        history, labels, _, _ = next(batches)
        x = history.to(device=device, dtype=torch.float32)
        targets = labels[:, -config.pred_len:, -1:] if config.features == 'MS' else labels[:, -config.pred_len:, :]
        y = targets.to(device=device, dtype=torch.float32)
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize(device)
    return {'training_ms_per_iter': (perf_counter() - started) * 1000 / steps,
            'peak_allocated_gb': torch.cuda.max_memory_allocated(device) / 1e9,
            'peak_reserved_gb': torch.cuda.max_memory_reserved(device) / 1e9,
            'parameters': sum(item.numel() for item in model.parameters()), 'last_batch_mse': loss.item()}


def run(profiles, limit, continue_on_error=False):
    import numpy as np
    import torch

    if not torch.cuda.is_available():
        raise SystemExit('A CUDA device is required for the performance profiles.')
    sys.path.insert(0, str(REPO))
    from data_provider.data_factory import data_provider
    from models.XLinear import Model

    device = torch.cuda.get_device_name()
    completed = 0
    failures = 0
    failure_log = OUTPUT / 'failures.jsonl'
    with gpu_lock():
        OUTPUT.mkdir(parents=True, exist_ok=True)
        for case, setup, target, expected in profiles:
            expected = dict(expected, device=device, torch_version=torch.__version__)
            if valid_receipt(target, expected):
                continue
            print(json.dumps(dict(expected, event='start', time=stamp()), ensure_ascii=False), flush=True)
            try:
                torch.cuda.empty_cache()
                values = profile(case, setup, Model, data_provider, torch, np)
                result = dict(expected, **values, event='result', time=stamp())
                temporary = target.with_suffix('.json.partial')
                temporary.write_text(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                os.replace(temporary, target)
            except Exception as error:
                failure = dict(expected, event='failure', time=stamp(), receipt=str(target),
                               error_type=type(error).__name__, error=str(error))
                line = json.dumps(failure, ensure_ascii=False)
                with failure_log.open('a', encoding='utf-8') as output:
                    print(line, file=output)
                print(line, file=sys.stderr, flush=True)
                if not continue_on_error:
                    raise
                failures += 1
                # The next iteration clears the CUDA cache after this traceback is released.
                continue
            print(json.dumps(result, ensure_ascii=False), flush=True)
            completed += 1
            if limit and completed >= limit:
                break
    if failures:
        raise SystemExit(f'{failures} profile case(s) failed. See {failure_log}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'status', 'run'))
    parser.add_argument('--figure', nargs='+', type=int, choices=(1, 4, 8))
    parser.add_argument('--limit', type=int)
    parser.add_argument('--require-complete', action='store_true')
    parser.add_argument('--continue-on-error', action='store_true',
                        help='Attempt the remaining profiles after recording a failed case')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    manifest = load_manifest()
    profiles = []
    for case in manifest['hooks']['xlinear_profiles']:
        if args.figure and case['figure'] not in args.figure:
            continue
        setup = setup_for(case, manifest)
        expected = dict(case, data_sha256=setup['data_sha256'], recipe_sha256=setup['recipe_sha256'],
                        model_sha256=current_model_digest(), performance_scope=SCOPE)
        profiles.append((case, setup, receipt_path(case), expected))
    if args.action == 'run':
        run(profiles, args.limit, args.continue_on_error)
        return
    rows = [dict(expected, receipt=str(target), done=valid_receipt(target, expected))
            for _, _, target, expected in profiles]
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    if args.require_complete and not all(row['done'] for row in rows):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
