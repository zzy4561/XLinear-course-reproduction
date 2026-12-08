"""Run one frozen SPEE shard and atomically spool validated result receipts."""

import argparse
import csv
from datetime import datetime, timezone
from itertools import zip_longest
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import BadZipFile, ZipFile

import shards
from plot_paper_tables import external_provenance


campaign = shards.campaign
profile_spee = shards.profile_spee
external_audit = shards.external_audit
RESULTS = campaign.PROJECT / 'results' / 'cluster'


def write_json(path, value):
    temporary = path.with_suffix('.json.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def gpu_identity(expected, state_root):
    if sys.platform != 'linux' or sys.version_info[:2] != (3, 11):
        raise RuntimeError('The cluster worker requires Linux and Python 3.11')
    query = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name', '--format=csv,noheader'], text=True)
    gpus = [tuple(field.strip() for field in row) for row in csv.reader(query.splitlines())]
    selected = os.environ.get('CUDA_VISIBLE_DEVICES')
    matches = [(uuid, name) for index, uuid, name in gpus
               if name.endswith(expected) and (selected is None or selected in (index, uuid))]
    if len(matches) != 1:
        raise RuntimeError(f'Expected one {expected} GPU, found {gpus}')
    uuid, name = matches[0]
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid
    import torch

    if (torch.__version__ != '2.6.0+cu124' or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != name):
        raise RuntimeError(f'Expected {name} with torch 2.6.0+cu124; detected torch {torch.__version__}')
    hardware = dict(gpu_uuid=uuid, gpu_name=name, torch_version=torch.__version__, cuda_version=torch.version.cuda)
    path = state_root / 'hardware.json'
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != hardware:
            raise RuntimeError('Physical GPU or CUDA environment differs from the recorded shard')
    else:
        write_json(path, hardware)
    return hardware


def tasks_for(node):
    cases = {case['case_id']: case for case in campaign.load_manifest()['cases']}
    traffic = [case_id for case_id in node['training'] if cases[case_id]['dataset'] == 'traffic'
               and cases[case_id]['mode'] == 'M' and cases[case_id]['horizon'] in (336, 720)]
    horizon_groups = ([case_id for case_id in traffic if cases[case_id]['horizon'] == horizon]
                      for horizon in (720, 336))
    priority_training = [case_id for pair in zip_longest(*horizon_groups) for case_id in pair if case_id]
    priority_external = [job for job in node['external'] if job['group'] == 'table5'
                         and job['dataset'] == 'pems07' and job['model'] == 'PatchTST']
    for job, case_id in zip_longest(priority_external, priority_training):
        if job:
            yield 'external', job['task_id'], job
        if case_id:
            yield 'training', case_id, cases[case_id]
    # Keep each timing comparison on the same GPU and interleave the remaining accuracy runs.
    for profile in node['profiles']:
        yield 'profile', profile_spee.receipt_path(profile).stem, profile
    for external in node['external']:
        if external['group'] in shards.EXTERNAL_PROFILES:
            yield 'external', external['task_id'], external
    external = iter(sorted((job for job in node['external'] if job['group'] not in shards.EXTERNAL_PROFILES
                            and job not in priority_external),
                           key=lambda job: (not job['prediction_indices'], job['group'], job['task_id'])))
    training = [case_id for case_id in node['training'] if case_id not in priority_training]
    for index, case_id in enumerate(training):
        yield 'training', case_id, cases[case_id]
        if index % 4 == 0 and (job := next(external, None)) is not None:
            yield 'external', job['task_id'], job
    for job in external:
        yield 'external', job['task_id'], job


def run_training(case, hardware):
    campaign.run([case], limit=None, continue_on_error=False, resume_epochs=True)
    receipt = campaign.case_status(case)
    if receipt['state'] != 'measured':
        raise RuntimeError(f'No unambiguous measured training receipt: {receipt["state"]}')
    start, result = receipt['start'], receipt['result']
    if start['hardware'] != hardware['gpu_name'] or start['torch_version'] != hardware['torch_version']:
        raise RuntimeError('Training result does not match the physical node environment')
    log = campaign.WORKSPACE / receipt['log']
    files = [campaign.log_artifact(result, key, log, archived=False)
             for key in ('checkpoint_file', 'predictions_file') if key in result]
    return log, files


def run_profile(case, hardware):
    setup = profile_spee.setup_for(case, campaign.load_manifest())
    expected = dict(case, data_sha256=setup['data_sha256'], recipe_sha256=setup['recipe_sha256'],
                    model_sha256=campaign.current_model_digest(), performance_scope=profile_spee.SCOPE,
                    gpu_uuid=hardware['gpu_uuid'])
    target = profile_spee.receipt_path(case)
    profile_spee.run([(case, setup, target, expected)], limit=None)
    if not profile_spee.valid_receipt(target, expected):
        raise RuntimeError('No valid timing receipt for the bound physical GPU')
    return target, []


def external_evidence(job, directory, hardware, require_checkpoint=False):
    target = directory / f'{job["task_id"]}.jsonl'
    record, reason = external_audit.finished_log(target, 2025)
    if reason:
        raise RuntimeError(f'No valid comparator receipt: {reason}')
    digests = {row['data_sha256'] for row in campaign.load_manifest()['scenarios'].values()
               if row['dataset'] == job['dataset']}
    if len(digests) != 1:
        raise RuntimeError(f'No unique frozen data fingerprint for {job["dataset"]}')
    expected = dict(group=job['group'], model=job['model'], dataset=job['dataset'], seq_len=job['lookback'],
                    horizon=job['horizon'], features=job['mode'], device='cuda', hardware=hardware['gpu_name'],
                    torch_version=hardware['torch_version'], data_sha256=next(iter(digests)))
    if any(record.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f'Comparator result does not match the shard job: {job["task_id"]}')
    if job['batch'] is not None and record['effective_config']['batch_size'] != job['batch']:
        raise RuntimeError('Comparator result does not use the frozen batch size')
    if not external_provenance(record, job['group']):
        raise RuntimeError('Comparator result is missing required protocol or measurement evidence')
    files = []
    if job['prediction_indices']:
        prediction = external_audit.artifact(target, record)
        if prediction is None or prediction['test_indices'] != job['prediction_indices']:
            raise RuntimeError('Comparator output is missing one or more requested prediction windows')
        if job['covers'] and record['effective_config']['batch_size'] != external_audit.FIGURE5_BATCH_SIZE:
            raise RuntimeError('Figure 5 traces require the published PEMS03 batch size')
        files.append(target.with_suffix('.predictions.npz'))
    if require_checkpoint and job['group'] not in shards.EXTERNAL_PROFILES and 'checkpoint_file' not in record:
        raise RuntimeError('Comparator training did not save the best-validation weights')
    if 'checkpoint_file' in record:
        checkpoint = campaign.log_artifact(record, 'checkpoint_file', target, archived=False)
        if checkpoint.resolve() != target.with_suffix('.checkpoint.pt').resolve():
            raise RuntimeError('Comparator checkpoint is outside its assigned output')
        try:
            with ZipFile(checkpoint) as archive:
                names = archive.namelist()
        except BadZipFile as error:
            raise RuntimeError('Comparator checkpoint is not a complete PyTorch archive') from error
        if not any(name.endswith('/data.pkl') for name in names) or not any('/data/' in name for name in names):
            raise RuntimeError('Comparator checkpoint does not contain PyTorch state data')
        files.append(checkpoint)
    return target, files


def run_external(job, workspace, attempt_id, hardware):
    output = workspace / 'external'
    try:
        return external_evidence(job, output, hardware)
    except (RuntimeError, OSError, ValueError, KeyError, TypeError):
        pass
    command = [sys.executable, '-B', '-u', str(shards.DIRECTORY / 'external_resumable.py'),
               '--output', str(output), '--device', 'cuda', '--group', job['group'], '--datasets', job['dataset'],
               '--models', job['model'], '--input-lengths', str(job['lookback']), '--horizons', str(job['horizon']),
               *job['options']]
    if job['batch'] is not None:
        command.extend(['--batch-size', str(job['batch'])])
    if job['prediction_indices']:
        command.extend(['--prediction-indices', *map(str, job['prediction_indices'])])
    with (workspace / f'{attempt_id}.log').open('x', encoding='utf-8') as stream:
        with campaign.gpu_lock():
            subprocess.run(command, cwd=campaign.PROJECT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    return external_evidence(job, output, hardware, require_checkpoint=True)


def publish(root, node, task_id, kind, attempt_id, result, files, gpu_uuid):
    spool = root / 'spool' / task_id
    spool.mkdir(parents=True, exist_ok=True)
    staging = spool / f'.partial-{attempt_id}'
    staging.mkdir()
    digests = {}
    for path in (result, *files):
        os.link(path, staging / path.name)
        digests[path.name] = campaign.sha256(path)
    write_json(staging / 'receipt.json', dict(schema=1, node=node, task_id=task_id, kind=kind,
               returncode=0, result=result.name, files=digests, gpu_uuid=gpu_uuid,
               finished_at=campaign.stamp(), workspace=campaign.WORKSPACE.as_posix()))
    staging.rename(spool / attempt_id)


def existing_receipt(root, node, task_id, kind, gpu_uuid):
    paths = sorted((root / 'spool' / task_id).glob('attempt-*/receipt.json'))
    if not paths:
        return None
    if len(paths) > 1:
        raise RuntimeError(f'Multiple immutable receipts for {task_id}')
    path = paths[0]
    row = json.loads(path.read_text(encoding='utf-8'))
    required = dict(schema=1, node=node, task_id=task_id, kind=kind, returncode=0, gpu_uuid=gpu_uuid,
                    workspace=campaign.WORKSPACE.as_posix())
    files = row['files']
    if (any(row.get(key) != value for key, value in required.items()) or row['result'] not in files
            or any(name in ('', '.', '..') or Path(name).name != name
                   or campaign.sha256(path.parent / name) != digest for name, digest in files.items())):
        raise RuntimeError(f'Invalid immutable result receipt {path}')
    return path.parent.name


def run(node, shard, tasks):
    import fcntl

    root = RESULTS / node
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'worker.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        hardware = gpu_identity(shard['gpu'], root)
        finished = {}
        failures = {}
        status_path = root / 'status.json'

        def status(state, current=None):
            info = dict(node=node, state=state, gpu_uuid=hardware['gpu_uuid'], updated=campaign.stamp(),
                        tasks=len(tasks), current=current, finished=finished, failures=failures)
            write_json(status_path, info)

        status('recovering')
        for kind, task_id, _ in tasks:
            try:
                existing = existing_receipt(root, node, task_id, kind, hardware['gpu_uuid'])
            except (RuntimeError, OSError, ValueError, KeyError, TypeError) as error:
                failures[task_id] = dict(type=type(error).__name__, error=str(error))
                print(json.dumps(dict(task_id=task_id, **failures[task_id]), ensure_ascii=False), file=sys.stderr, flush=True)
                continue
            if existing:
                finished[task_id] = existing
        for kind, task_id, job in tasks:
            if task_id in finished or task_id in failures:
                continue
            attempt_id = datetime.now(timezone.utc).strftime('attempt-%Y%m%d-%H%M%S-%f')
            current = dict(kind=kind, task_id=task_id, attempt=attempt_id)
            status('running', current)
            print(json.dumps(dict(event='start', **current), ensure_ascii=False), flush=True)
            try:
                if kind == 'training':
                    result, artifacts = run_training(job, hardware)
                elif kind == 'profile':
                    result, artifacts = run_profile(job, hardware)
                else:
                    workspace = root / 'work' / task_id
                    workspace.mkdir(parents=True, exist_ok=True)
                    result, artifacts = run_external(job, workspace, attempt_id, hardware)
                publish(root, node, task_id, kind, attempt_id, result, artifacts, hardware['gpu_uuid'])
            except (Exception, SystemExit) as error:
                failures[task_id] = dict(attempt=attempt_id, type=type(error).__name__, error=str(error))
                print(json.dumps(dict(task_id=task_id, **failures[task_id]), ensure_ascii=False), file=sys.stderr, flush=True)
            else:
                finished[task_id] = attempt_id
                print(json.dumps(dict(event='published', **current), ensure_ascii=False), flush=True)
        status('needs-retry' if failures else 'complete')
        if failures:
            raise SystemExit(f'{len(failures)} tasks need inspection; see {status_path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--node', choices=shards.NODES, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    plan = shards.read()
    shard = plan['nodes'][args.node]
    tasks = list(tasks_for(shard))
    if len(tasks) != len({task_id for _, task_id, _ in tasks}):
        raise ValueError(f'Duplicate task in {args.node} shard')
    if args.dry_run:
        print(json.dumps(dict(node=args.node, gpu=shard['gpu'], tasks={kind: len(shard[kind])
                         for kind in ('training', 'profiles', 'external')}, first=tasks[0][1])))
        return
    run(args.node, shard, tasks)


if __name__ == '__main__':
    main()
