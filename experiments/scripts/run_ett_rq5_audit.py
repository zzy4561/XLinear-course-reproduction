"""Run one-factor checks against the exact ETTh1 author-entry configuration."""
import argparse
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys


ROOT = Path(__file__).resolve().parent / 'XLinear-course-reproduction'
sys.path.insert(0, str(ROOT / 'project'))
from official import author_args, replace_arg


def clip_worker(arguments):
    sys.path.insert(0, str(ROOT))
    from diagnostics import TrainQuantileClippedETT
    from data_provider import data_factory

    print('Input only: training 1st–99th percentile bounds for each channel.', flush=True)
    data_factory.data_dict['ETTh1'] = TrainQuantileClippedETT
    sys.argv = ['run_longExp.py', *arguments]
    runpy.run_path(str(ROOT / 'run_longExp.py'), run_name='__main__')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--logs', required=True, type=Path)
    parser.add_argument('--checkpoints', required=True, type=Path)
    args = parser.parse_args()
    out, checkpoints = args.logs.resolve(), args.checkpoints.resolve()
    out.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    results = {}
    for condition in ('baseline', 'clip-history', 'double-lr', 'three-epochs', 'amp'):
        command_args = author_args('ETTh1')
        replace_arg(command_args, '--random_seed', 2025)
        replace_arg(command_args, '--model_id', f'ETTh1_96_96_rq5_{condition}')
        command_args += ['--num_workers', '0', '--checkpoints', str(checkpoints)]
        program = ['run_longExp.py']
        if condition == 'clip-history':
            program = [str(Path(__file__).resolve()), '--clip-worker']
        elif condition == 'double-lr':
            initial = float(command_args[command_args.index('--learning_rate') + 1])
            replace_arg(command_args, '--learning_rate', initial * 2)
        elif condition == 'three-epochs':
            replace_arg(command_args, '--train_epochs', 3)
        elif condition == 'amp':
            command_args.append('--use_amp')
        command = [sys.executable, '-u', *program, *command_args]
        path = out / f'ett-rq5-{condition}.log'
        print(f'Running {condition}', flush=True)
        with path.open('w', encoding='utf-8') as log:
            print(shlex.join(command[1:]), file=log, flush=True)
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                           env={**os.environ, 'PYTHONUTF8': '1'})
        body = path.read_text(encoding='utf-8')
        mse, mae = re.findall(r'^mse:([0-9.eE+-]+), mae:([0-9.eE+-]+)', body, re.MULTILINE)[-1]
        results[condition] = dict(mse=float(mse), mae=float(mae),
                                  epochs=len(re.findall(r'^Epoch: \d+, Steps:', body, re.MULTILINE)), log=path.name)
        print(condition, results[condition], flush=True)
    baseline = results['baseline']
    for result in results.values():
        result['mse_delta'] = result['mse'] - baseline['mse']
        result['mae_delta'] = result['mae'] - baseline['mae']
    (out / 'ett-rq5-sensitivity.json').write_text(json.dumps(results, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--clip-worker':
        clip_worker(sys.argv[2:])
    else:
        main()
