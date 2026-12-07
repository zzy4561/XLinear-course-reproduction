import argparse
import hashlib
import json
from pathlib import Path

import torch

from traffic_calendar_diagnostic import RUN, L, base, load_inputs, templates, windows

SEED = 2025
WIDTH = 1024
EPOCHS = 3


def train_variant(name, dataset, seed):
    output = RUN / ('seed-' + str(seed)) / name
    output.mkdir(parents=True, exist_ok=True)
    log_path = output / 'train.jsonl'
    checkpoint = output / 'checkpoint.pt'
    if checkpoint.is_file() and log_path.is_file():
        events = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()]
        if events[-1]['event'] == 'checkpoint_identity':
            print('Already completed', seed, name, flush=True)
            return
    mode = 'x'
    with log_path.open(mode, encoding='utf-8') as log_file:
        def log(fields):
            row = json.dumps(fields, allow_nan=False)
            print(row, file=log_file, flush=True)
            print(row, flush=True)

        log(dict(event='start', variant=name, seed=seed, epochs=EPOCHS, width=WIDTH,
                 temporal_width=base.TEMPORAL_WIDTH, variable_width=64, batch=base.BATCH,
                 train_windows=len(dataset['train'][0]), val_windows=len(dataset['val'][0])))
        base.train_model(base.make_model(seed), dataset, seed, EPOCHS, checkpoint, log)
        log(dict(event='checkpoint_identity', sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest()))
    torch.cuda.empty_cache()


def protocol():
    return dict(history=96, horizon=96, narrow_width=WIDTH, t_ff=400, c_ff=64, seed_pilot=SEED,
                epochs=EPOCHS, batch=base.BATCH, device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                dataset_sha256=base.TRAFFIC_SHA256, weekly_template='train-only per-sensor median by hour of week',
                training='identical BF16 AMP fused Adam budget and validation-MSE checkpoint selection',
                gate='pilot must beat existing full-width validation MSE and MAE to proceed to a new test comparison',
                performance='time baseline and candidate via equivalent split at batch 1 and tile256 at batch 16')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seeds', type=int, nargs='+', default=[SEED])
    parser.add_argument('--variants', nargs='+', choices=['calendar', 'narrow'], default=['calendar', 'narrow'])
    args = parser.parse_args()
    base.WIDTH = WIDTH
    values, phase, bounds = load_inputs()
    end = bounds['val'][1]
    values, phase = values[:end], phase[:end]
    bounds = {key: value for key, value in bounds.items() if key != 'test'}
    table = templates(values, phase, bounds['train'][1])['week_median']
    (RUN / 'candidate-protocol.json').write_text(json.dumps(protocol(), indent=2), encoding='utf-8')
    data_rows = {'calendar': values - table[phase], 'narrow': values}
    for seed in args.seeds:
        for name in args.variants:
            dataset = {key: (w[:, :L], w[:, L:]) for key, w in windows(data_rows[name], bounds).items()}
            train_variant(name, dataset, seed)


if __name__ == '__main__':
    main()
