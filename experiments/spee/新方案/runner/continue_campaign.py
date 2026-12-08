"""Continue the single-GPU experiment queue after the pilot receipts pass."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

import campaign


HOME = campaign.PROJECT
SUPERVISOR = HOME / 'results' / 'supervisor'


def run_stage(name, entry, *options, exclusive=False):
    command = [sys.executable, '-B', '-u', str(campaign.RUNNER / entry), *options]
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    log = SUPERVISOR / f'{stamp}-{name}.log'
    with log.open('x', encoding='utf-8') as stream:
        print(subprocess.list2cmdline(command), file=stream, flush=True)
        env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUTF8': '1',
               'MPLCONFIGDIR': str(SUPERVISOR / 'mpl')}
        if exclusive:
            with campaign.gpu_lock():
                status = subprocess.run(command, cwd=HOME, env=env,
                                        stdout=stream, stderr=subprocess.STDOUT).returncode
        else:
            status = subprocess.run(command, cwd=HOME, env=env,
                                    stdout=stream, stderr=subprocess.STDOUT).returncode
    record = dict(stage=name, returncode=status, log=str(log), time=campaign.stamp())
    with (SUPERVISOR / 'stages.jsonl').open('a', encoding='utf-8') as stream:
        print(json.dumps(record, ensure_ascii=False), file=stream)
    print(json.dumps(record, ensure_ascii=False), flush=True)
    return status


def external_stages():
    for name, group, flags in (
        ('table2', 'table2', ('--cuda-graph',)),
        ('table3-gtd-n', 'table3', ('--datasets', 'gtd_n', '--models', 'PatchTST',
          '--horizons', '720', '--patch-token-chunk', '512', '--patch-target-eval')),
        ('table3-gtd-s', 'table3', ('--datasets', 'gtd_s', '--models', 'PatchTST',
          '--patch-token-chunk', '512', '--patch-target-eval')),
        ('table5-timexer', 'table5', ('--models', 'TimeXer', '--cuda-graph')),
        ('table5-patchtst', 'table5', ('--models', 'PatchTST', '--patch-token-chunk', '512',
          '--patch-target-eval')),
        ('figure3', 'figure3', ('--prediction-indices', '0', '--cuda-graph')),
        ('figure5-timexer', 'figure5', ('--models', 'TimeXer',
          '--prediction-indices', '2240', '4160', '--cuda-graph')),
        ('figure5-patchtst', 'figure5', ('--models', 'PatchTST',
          '--prediction-indices', '2240', '4160', '--patch-token-chunk', '512', '--patch-target-eval')),
        ('figure4-accuracy', 'figure4-accuracy', ('--cuda-graph',)),
        ('figure1-profile', 'figure1', ()),
        ('figure4-profile', 'figure4', ()),
        ('figure8-profile', 'figure8', ()),
    ):
        yield name, ('run', '--output', f'results/external/{name}', '--group', group,
                     '--device', 'cuda', '--continue-on-error', *flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-pid', type=int)
    args = parser.parse_args()
    SUPERVISOR.mkdir(parents=True, exist_ok=True)
    if args.wait_pid:
        if args.wait_pid < 1:
            parser.error('--wait-pid must be a valid positive process ID.')
        subprocess.run(['pwsh', '-NoProfile', '-NonInteractive', '-Command',
                        f'Wait-Process -Id {args.wait_pid} -ErrorAction SilentlyContinue'], check=False)
    if run_stage('pilot-verify', 'campaign.py', 'status', '--phase', 'pilot', '--require-complete'):
        raise SystemExit('Pilot has outstanding evidence; full runs were not started.')

    failed = []

    def stage(name, entry, *options, exclusive=False):
        if run_stage(name, entry, *options, exclusive=exclusive):
            failed.append(name)

    stage('native-author', 'native_reference.py', exclusive=True)
    stage('pilot-figures', 'plot_spee.py', '--logs', 'results', '--output', 'reports/spee')
    pilot = campaign.load_manifest()['cases']
    anchor = {case['method']: campaign.case_status(case)['result']['checkpoint_file']
              for case in pilot if case['phase'] == 'pilot' and case['dataset'] == '425012'
              and case['seed'] == 2025 and case['method'] in ('original', 'spee')}
    stage('pilot-inference', 'benchmark_inference.py', '--original', anchor['original'],
          '--spee', anchor['spee'], '--output', 'results/profiles/do425012-inference.json', exclusive=True)
    for phase in ('official-original', 'official-spee', 'controlled'):
        stage(phase, 'campaign.py', 'run', '--phase', phase, '--continue-on-error')
    stage('profiles', 'profile_spee.py', 'run', '--continue-on-error')
    for name, call in external_stages():
        stage(f'external-{name}', 'external/run_comparators.py', *call)
    stage('external-audit', 'external/run_comparators.py', 'audit', '--output', 'reports/external-audit')
    stage('refresh-figures', 'plot_spee.py', '--logs', 'results', '--output', 'reports/spee')
    stage('prediction-figures', 'plot_paper_examples.py', '--output', 'reports/paper-examples')
    stage('profile-receipts', 'profile_spee.py', 'status', '--require-complete')
    stage('full-training-receipts', 'campaign.py', 'status', '--require-complete')
    if failed:
        raise SystemExit('Stages needing review: ' + ', '.join(failed))


if __name__ == '__main__':
    main()
