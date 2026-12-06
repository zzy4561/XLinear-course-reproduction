import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def author_args(dataset):
    path = ROOT / f'script/forcast_exogenous/{dataset.lower()}_ms.sh'
    contents = path.read_text(encoding='utf-8')
    variables = dict(re.findall(r'^(\w+)=(\S+)$', contents, re.MULTILINE))
    command = contents.replace('\\\n', ' ').split('python -u run_longExp.py ', 2)[1]
    return shlex.split(re.sub(r'\$(\w+)', lambda match: variables[match[1]], command))


def replace_arg(args, name, value):
    args[args.index(name) + 1] = str(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['ETTh1', 'ETTh2'])
    parser.add_argument('--seed', type=int, default=2025)
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--log', type=Path, required=True)
    cli = parser.parse_args()
    args = author_args(cli.dataset)
    replace_arg(args, '--random_seed', cli.seed)
    args.extend(['--num_workers', str(cli.workers)])
    command = [sys.executable, '-u', 'run_longExp.py', *args]
    print(shlex.join(command), flush=True)
    cli.log.parent.mkdir(parents=True, exist_ok=True)
    with cli.log.open('w', encoding='utf-8') as log:
        log.write(shlex.join(command[1:]) + '\n')
        log.flush()
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, 'PYTHONUTF8': '1'})


if __name__ == '__main__':
    main()
