"""Produce independently seeded Traffic336 checkpoints with the existing original recipe."""

import argparse
import hashlib
import json

import run_traffic_336_train as original


def main():
    args = argparse.ArgumentParser()
    args.add_argument('--seeds', nargs='+', type=int, default=[2026, 2027])
    seeds = args.parse_args().seeds
    run = original.WORK / 'traffic-reconciliation-336'
    run.mkdir(exist_ok=True)
    splits = original.base.read_splits(original.DATA)
    for seed in seeds:
        path = run / f'seed-{seed}.pt'
        log_path = run / f'seed-{seed}.jsonl'
        if log_path.exists():
            rows = [json.loads(line) for line in log_path.read_text().splitlines()]
            if rows[-1]['event'] != 'checkpoint_identity':
                raise RuntimeError(f'Incomplete run {log_path}')
            assert hashlib.sha256(path.read_bytes()).hexdigest() == rows[-1]['sha256']
            continue
        original.SEED = seed
        with log_path.open('x', encoding='utf-8') as handle:
            def emit(value):
                line = json.dumps(value, allow_nan=False)
                print(line, file=handle, flush=True)
                print(line, flush=True)

            emit(dict(event='start', seed=seed, horizon=336, history=96, epochs=original.EPOCHS,
                      training_batch=original.base.BATCH, dataset_sha256=original.base.TRAFFIC_SHA256))
            original.base.train_model(original.make_model(), splits, seed, original.EPOCHS, path, emit)
            emit(dict(event='checkpoint_identity', sha256=hashlib.sha256(path.read_bytes()).hexdigest()))


if __name__ == '__main__':
    main()
