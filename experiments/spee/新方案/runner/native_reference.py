"""Run the unmodified training entry for the ETTh1 Table 2 anchor."""

import argparse
from pathlib import Path
import re
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT / 'repository'
DATA = PROJECT.parent / 'xian' / 'work' / 'dl12-data' / 'dataset'
sys.path.insert(0, str(REPO))

from project.official import author_args, replace_arg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', action='store_true')
    args = parser.parse_args()
    output = PROJECT / 'results' / 'native-author'
    log = output / 'etth1-ms-96-96-2025.log'
    recipe = author_args('ETTh1')
    replace_arg(recipe, '--root_path', str(DATA))
    replace_arg(recipe, '--model_id', 'ETTh1_96_96_author2025')
    recipe.extend(('--num_workers', '0', '--checkpoints', str(output / 'checkpoints')))
    command = [sys.executable, '-B', '-u', 'run_longExp.py', *recipe]
    if args.plan:
        print(subprocess.list2cmdline(command))
        return
    output.mkdir(parents=True, exist_ok=True)
    if log.exists() and re.search(r'(?im)^mse\s*:', log.read_text(encoding='utf-8', errors='replace')):
        print(log)
        return
    temporary = log.with_suffix('.running.log')
    with temporary.open('w', encoding='utf-8') as stream:
        print(subprocess.list2cmdline(command), file=stream, flush=True)
        subprocess.run(command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=True)
    if not re.search(r'(?im)^mse\s*:', temporary.read_text(encoding='utf-8', errors='replace')):
        raise RuntimeError(f'No final author metric in {temporary}')
    temporary.replace(log)
    print(log)


if __name__ == '__main__':
    main()
