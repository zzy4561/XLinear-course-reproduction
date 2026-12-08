"""Verify downloaded cluster receipts and publish them into the local campaign."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import BadZipFile, ZipFile


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaign
import profile_spee
from plot_paper_tables import external_provenance


NODES = ('edge-a', 'edge-b', 'backup')
FILE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*')
DIGEST = re.compile(r'[0-9a-f]{64}')
ARTIFACTS = {'checkpoint_file': '.checkpoint.pt', 'predictions_file': '.predictions.npz'}
WINDOWS_RESERVED = {'CON', 'PRN', 'AUX', 'NUL', *[f'COM{i}' for i in range(1, 10)],
                    *[f'LPT{i}' for i in range(1, 10)]}


def name(value):
    if (not isinstance(value, str) or not FILE_NAME.fullmatch(value) or value.endswith('.')
            or value.split('.', 1)[0].upper() in WINDOWS_RESERVED):
        raise ValueError('Invalid spool file or directory name')
    return value


def read_receipt(raw, node, task_id):
    receipt = json.loads(raw)
    if (not isinstance(receipt, dict) or receipt.get('schema') != 1 or node not in NODES
            or receipt.get('node') != node or receipt.get('task_id') != task_id
            or type(receipt.get('returncode')) is not int or receipt['returncode'] != 0
            or receipt.get('kind') not in ('training', 'profile', 'external')):
        raise ValueError('Receipt identity, schema or return code is invalid')
    files = receipt.get('files')
    result = name(receipt.get('result'))
    if not isinstance(files, dict) or result not in files:
        raise ValueError('Receipt is missing its file inventory or result')
    for filename, digest in files.items():
        if (name(filename).casefold() == 'receipt.json'
                or not isinstance(digest, str) or not DIGEST.fullmatch(digest)):
            raise ValueError('Invalid spool file digest or reserved filename')
    if len({filename.casefold() for filename in files}) != len(files):
        raise ValueError('Spool has filenames that collide on Windows')
    return receipt


def verify_files(bundle, files):
    for filename, expected in files.items():
        path = bundle / filename
        if path.is_symlink() or not path.is_file() or campaign.sha256(path) != expected:
            raise ValueError(f'Spool file is missing or differs from its receipt: {filename}')


def input_path(value, remote, workspace):
    if not isinstance(value, str) or not value.startswith('/') or not remote:
        return value
    path = PurePosixPath(value)
    if not path.is_relative_to(remote):
        return value
    relative = path.relative_to(remote)
    if relative.parts and relative.parts[0] in ('新方案', 'xian') and '..' not in relative.parts:
        return str(workspace.joinpath(*relative.parts))
    return value


def prepare_log(bundle, receipt, staging, destination, workspace, remote_workspace):
    filename = receipt['result']
    raw = (bundle / filename).read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if (Path(filename).suffix != '.jsonl' or not raw.endswith(b'\n') or len(rows) < 2
            or any(not isinstance(row, dict) for row in rows)
            or rows[0].get('event') != 'start' or rows[-1].get('event') != 'result'
            or sum(row.get('event') == 'start' for row in rows) != 1
            or sum(row.get('event') == 'result' for row in rows) != 1):
        raise ValueError('Result is missing a unique start and terminal record')
    log = staging / filename
    artifacts = {key: log.with_suffix(suffix).name for key, suffix in ARTIFACTS.items()}
    files = receipt['files']
    for artifact in artifacts.values():
        if artifact in files:
            source, target = bundle / artifact, staging / artifact
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
    remote = PurePosixPath(remote_workspace) if remote_workspace else None
    for row in rows:
        for key in ('author_script', 'author_recipe', 'architecture_recipe', 'data_file'):
            if key in row:
                row[key] = input_path(row[key], remote, workspace)
        if isinstance(row.get('effective_config'), dict) and 'root_path' in row['effective_config']:
            config = row['effective_config']
            config['root_path'] = input_path(config['root_path'], remote, workspace)
        for key, artifact in artifacts.items():
            if key in row:
                if (not isinstance(row[key], str) or PurePosixPath(row[key]).name != artifact
                        or artifact not in files):
                    raise ValueError(f'Invalid {key} or artifact missing from receipt')
                row[key] = artifact
        if isinstance(row.get('run_id'), str) and row['run_id'].startswith('/'):
            run_name = PurePosixPath(row['run_id']).name
            if run_name not in (filename, log.stem):
                raise ValueError('Absolute run_id does not identify the result log')
            row['run_id'] = str(destination / run_name)
    write_log(log, rows)
    return log, rows


def write_log(log, rows):
    with log.open('w', encoding='utf-8', newline='\n') as output:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=output)


def workspace_root(workspace):
    workspace = Path(workspace).resolve()
    if workspace != campaign.WORKSPACE.resolve():
        raise ValueError('Use the cluster runner in the local campaign workspace')
    return workspace


class Merger:
    def __init__(self, workspace):
        self.workspace = workspace_root(workspace)
        self.project = self.workspace / '新方案'
        self.cluster = self.project / '.cluster'
        self.manifest = campaign.load_manifest()
        self.cases = {case['case_id']: case for case in self.manifest['cases']}
        self.profiles = {profile_spee.receipt_path(row).stem: row
                         for row in self.manifest['hooks']['xlinear_profiles']}
        self.controlled = defaultdict(list)
        self.data = defaultdict(dict)
        for case in self.cases.values():
            if case['protocol'] == 'controlled':
                self.controlled[case['scenario_id']].append(case)
        for setup in self.manifest['scenarios'].values():
            self.data[setup['dataset']][setup['data_sha256']] = self.workspace / setup['data_path']
        shards = json.loads((self.project / 'runner/cluster/shards.json').read_text(encoding='utf-8'))
        if (shards['campaign_sha256'] != campaign.sha256(campaign.MANIFEST)
                or shards['model_sha256'] != campaign.current_model_digest()):
            raise ValueError('Local campaign or model differs from the frozen shard')
        self.assigned = {}
        self.external = {}
        for node, queue in shards['nodes'].items():
            for task_id in queue['training']:
                self.assigned['training', task_id] = node
            for row in queue['profiles']:
                self.assigned['profile', profile_spee.receipt_path(row).stem] = node
            for job in queue['external']:
                self.assigned['external', job['task_id']] = node
                self.external[job['task_id']] = job
        self.external_root = self.project / 'results/external'
        self.audit = None
        self.existing_external = None

    def load_external(self):
        path = self.workspace / 'xian/work/dl-full-baselines/summarize_external.py'
        self.audit = SimpleNamespace(**runpy.run_path(str(path)))
        roots = (self.workspace / 'xian/work/dl-full-results/externals', self.external_root)
        self.existing_external, _, _ = self.audit.inventory(roots, 2025)

    def external_match(self, job, row, predictions):
        config = row.get('effective_config') or {}
        expected = job['prediction_indices']
        return (row.get('features') == job['mode'] and row.get('data_sha256') in self.data[job['dataset']]
                and (job['batch'] is None or config.get('batch_size') == job['batch'])
                and (not job['covers'] or config.get('batch_size') == self.audit.FIGURE5_BATCH_SIZE)
                and external_provenance(row, job['group'])
                and (not expected or predictions and set(expected).issubset(predictions['test_indices'])))

    def existing(self, kind, task_id):
        if kind == 'training':
            case = self.cases[task_id]
            status = campaign.case_status(case)
            if status['state'] in campaign.FINISHED:
                return self.workspace / status['log']
            if status['state'] == 'ambiguous':
                raise ValueError('Local campaign already has multiple valid receipts')
        elif kind == 'profile':
            case = self.profiles[task_id]
            target = profile_spee.receipt_path(case)
            if profile_spee.valid_receipt(target, self.profile_expected(case)):
                return target
            if target.exists():
                raise ValueError('Local profile path already exists and needs review')
        else:
            if self.audit is None:
                self.load_external()
            job = self.external[task_id]
            key = self.external_key(job)
            for entry in self.existing_external.get(key, []):
                if self.external_match(job, entry['record'], entry['predictions']):
                    return entry['path']
        return None

    def profile_expected(self, case):
        setup = profile_spee.setup_for(case, self.manifest)
        return dict(case, data_sha256=setup['data_sha256'], recipe_sha256=setup['recipe_sha256'],
                    model_sha256=campaign.current_model_digest(), performance_scope=profile_spee.SCOPE)

    def external_key(self, job):
        return self.audit.case_key(job['group'], job['dataset'], job['model'], job['lookback'], job['horizon'])

    def validate_training(self, task_id, log):
        case = self.cases[task_id]
        start, result = campaign.read_receipt(log, case, campaign.case_setup(case))
        if case['protocol'] == 'controlled':
            group = [dict(case, state='measured', start=start, result=result)]
            for other in self.controlled[case['scenario_id']]:
                if other['case_id'] == task_id:
                    continue
                status = campaign.case_status(other)
                if status['state'] in campaign.FINISHED:
                    group.append(dict(other, **status))
            issues = campaign.pair_discrepancies(group)
            if issues:
                raise ValueError('Controlled protocol differs from existing paired receipts: '
                                 + ', '.join(sorted({field for issue in issues for field in issue['fields']})))

    def validate_external(self, task_id, log):
        job = self.external[task_id]
        if log.name != f'{task_id}.jsonl':
            raise ValueError('Unexpected comparator result filename')
        row, reason = self.audit.finished_log(log, 2025)
        if reason:
            raise ValueError(f'Comparator result is invalid: {reason}')
        key = self.audit.case_key(row['group'], row['dataset'], row['model'], row['seq_len'], row['horizon'])
        predictions = self.audit.artifact(log, row)
        if key != self.external_key(job) or not self.external_match(job, row, predictions):
            raise ValueError('Comparator identity, data, batch, protocol or prediction evidence does not match')
        if job['group'] == 'table3' and not all(campaign.valid_number(row.get(f'test_{field}'))
                                                for field in ('nse', 'kge', 'mape')):
            raise ValueError('Table 3 comparator lacks finite NSE, KGE or MAPE')
        if 'checkpoint_file' in row:
            path = campaign.log_artifact(row, 'checkpoint_file', log, archived=False)
            try:
                with ZipFile(path) as checkpoint:
                    names = checkpoint.namelist()
            except BadZipFile as error:
                raise ValueError('Comparator checkpoint is not a complete PyTorch archive') from error
            if not any(name.endswith('/data.pkl') for name in names) or not any('/data/' in name for name in names):
                raise ValueError('Comparator checkpoint is missing state data')

    def publish(self, node, bundle, remote_workspace):
        task_id, attempt = name(bundle.parent.name), name(bundle.name)
        if bundle.is_symlink() or bundle.parent.is_symlink() or (bundle / 'receipt.json').is_symlink():
            raise ValueError('Spool bundle must contain regular directories and files')
        receipt = read_receipt((bundle / 'receipt.json').read_bytes(), node, task_id)
        kind = receipt['kind']
        assigned = self.assigned.get((kind, task_id))
        if node != assigned:
            raise ValueError('Spool task is outside the frozen node assignment')
        existing = self.existing(kind, task_id)
        if existing is not None:
            return dict(state='already-complete', log=campaign.rel(existing))
        verify_files(bundle, receipt['files'])
        self.cluster.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='publish-', dir=self.cluster) as temporary:
            staging = Path(temporary) / 'result'
            staging.mkdir()
            if kind == 'profile':
                target = profile_spee.receipt_path(self.profiles[task_id])
                if receipt['result'] != target.name:
                    raise ValueError('Unexpected profile result filename')
                local = staging / target.name
                shutil.copyfile(bundle / target.name, local)
                if not profile_spee.valid_receipt(local, self.profile_expected(self.profiles[task_id])):
                    raise ValueError('Profile evidence does not match the frozen case')
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(local, target)
                return dict(state='published', log=campaign.rel(target))
            suffix = sha256(attempt.encode('utf-8')).hexdigest()[:16]
            base = campaign.RESULTS if kind == 'training' else self.external_root
            destination = base / task_id / f'cluster-{node}-{suffix}'
            if destination.exists():
                raise ValueError('Publication directory already exists and needs review')
            remote = remote_workspace or receipt.get('workspace')
            log, rows = prepare_log(bundle, receipt, staging, destination, self.workspace, remote)
            if kind == 'training':
                self.validate_training(task_id, log)
            else:
                self.validate_external(task_id, log)
            for row in rows:
                for key in ARTIFACTS:
                    if key in row:
                        row[key] = str(destination / row[key])
            write_log(log, rows)
            destination.parent.mkdir(parents=True, exist_ok=True)
            os.rename(staging, destination)
            published_log = destination / log.name
            if kind == 'external':
                key = self.external_key(self.external[task_id])
                self.existing_external.setdefault(key, []).append(dict(
                    record=rows[-1], path=published_log, predictions=self.audit.artifact(published_log, rows[-1])))
            return dict(state='published', log=campaign.rel(published_log))


@contextmanager
def publication_lock(workspace):
    path = workspace / '新方案/.cluster/publication.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        if os.name == 'nt':
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        yield


def merge_spool(node, spool, workspace=campaign.WORKSPACE, remote_workspace=None):
    """Publish finished bundles without taking the local training GPU lock."""
    if node not in NODES:
        raise ValueError('Unknown cluster node')
    spool, workspace = Path(spool), workspace_root(workspace)
    rows = []
    with publication_lock(workspace):
        merger = Merger(workspace)
        for receipt in sorted(spool.glob('*/*/receipt.json')):
            bundle = receipt.parent
            try:
                outcome = merger.publish(node, bundle, remote_workspace)
            except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
                outcome = dict(state='rejected', reason=str(error))
            rows.append(dict(node=node, task_id=bundle.parent.name, attempt_id=bundle.name, **outcome))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('node', choices=NODES)
    parser.add_argument('--spool', type=Path)
    parser.add_argument('--remote-workspace', help='Linux root used by the downloaded receipts')
    args = parser.parse_args()
    spool = args.spool or campaign.PROJECT / '.cluster/incoming' / args.node / 'spool'
    rows = merge_spool(args.node, spool, remote_workspace=args.remote_workspace)
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return int(any(row['state'] == 'rejected' for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
