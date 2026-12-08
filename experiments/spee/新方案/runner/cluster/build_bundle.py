"""Pack the frozen experiment and verified receipts for an offline Linux checkout."""

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile


RUNNER = Path(__file__).resolve().parents[1]
WORKSPACE = RUNNER.parents[1]
DESTINATION = RUNNER.parent / 'results' / 'cluster' / 'bundle'
ARCHIVE = 'xian/work'
BASELINES = f'{ARCHIVE}/dl-full-baselines'
MANIFEST_NAME = 'BUNDLE-MANIFEST.json'
REPOS = {
    '新方案/repository': 'f4fd11240cfa6002e38751c20f63082f3e701e29',
    f'{ARCHIVE}/github-submit': '4a8c5cbfeb3b68eb2646a4ee975c3b85a0284dde',
    f'{BASELINES}/Time-Series-Library': '4e938a1767106324dd753b2a44832bf870a0252e',
    f'{BASELINES}/RTSF': '0fec00104f754f4fbf795b9b4da5fa2459b32e76',
    f'{BASELINES}/PatchTST-upstream': '204c21efe0b39603ad6e2ca640ef5896646ab1a9',
}
DEPENDENCIES = (
    'dl12-fast-repro/fast_repro.py',
    'dl12-training/cross_associative.py', 'dl12-training/cross_target.py', 'dl12-training/run.py',
    'dl-full-training/run_full.py', 'dl-full-training/split_multivariate_gates.py',
    'dl-full-training/variate_tail.py', 'dl-full-extensions/gates.py',
    'dl-full-baselines/fast_execution.py', 'dl-full-baselines/patch_token_chunk.py',
    'dl-full-baselines/run_baselines.py', 'dl-full-baselines/summarize_external.py',
    'dl-full-baselines/replay_patchtst_table6.py', 'dl-full-baselines/requirements-replay.txt',
    'dl-full-audit/published_scores.tsv', 'dl-full-audit/published_table8.tsv',
)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(repo, *args, **kwargs):
    return subprocess.check_output(['git', '--no-optional-locks', '-C', str(repo), *args], **kwargs)


def checked_path(root, name):
    path = root / name
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
        raise ValueError(f'Invalid bundle input: {name}')
    if any(part.lower().startswith(('.env', 'id_rsa', 'id_ed25519', 'credentials.'))
           or part.lower() in ('.netrc', '.git-credentials')
           or Path(part).suffix.lower() in ('.key', '.pem', '.pfx', '.kdbx')
           for part in Path(name).parts):
        raise ValueError('Potential credential file in bundle selection')
    return path


@contextmanager
def pinned_checkout(name, head, stage):
    """Build independent, remote-free Git metadata with one commit and its tree."""
    repo = WORKSPACE / name
    if git(repo, 'rev-parse', 'HEAD').decode('ascii').strip() != head:
        raise ValueError(f'Unexpected checkout revision: {name}')
    if git(repo, 'status', '--porcelain=v1', '--untracked-files=no'):
        raise ValueError(f'Tracked checkout changes: {name}')
    files = []
    objects = {head.encode('ascii'), git(repo, 'rev-parse', 'HEAD^{tree}').strip()}
    skip = []
    for data in git(repo, 'ls-tree', '-rzt', 'HEAD').split(b'\0'):
        if not data:
            continue
        metadata, path = data.split(b'\t', 1)
        mode, kind, obj = metadata.split()
        if mode not in (b'040000', b'100644', b'100755'):
            raise ValueError(f'Unsupported Git tree mode in {name}: {mode.decode()}')
        objects.add(obj)
        if kind == b'blob':
            relative = path.decode('utf-8')
            source = checked_path(repo, relative)
            if relative.startswith('DataSets/'):
                skip.append(path)
            else:
                files.append((f'{name}/{relative}', source, mode == b'100755'))

    with tempfile.TemporaryDirectory(dir=stage, prefix='git-') as directory:
        checkout = Path(directory)
        git(checkout, 'init', '--quiet', '--template=')
        meta = checkout / '.git'
        with tempfile.TemporaryFile(dir=stage) as pack:
            subprocess.run(['git', '--no-optional-locks', '-C', str(repo), 'pack-objects', '--stdout'],
                           input=b'\n'.join(sorted(objects)) + b'\n', stdout=pack, check=True)
            pack.seek(0)
            git(checkout, 'index-pack', '--stdin', stdin=pack)
        (meta / 'HEAD').write_bytes(head.encode('ascii') + b'\n')
        (meta / 'shallow').write_bytes(head.encode('ascii') + b'\n')
        (meta / 'refs' / 'heads' / 'bundle').write_bytes(head.encode('ascii') + b'\n')
        (meta / 'description').unlink(missing_ok=True)
        git(checkout, 'read-tree', 'HEAD')
        if skip:
            git(checkout, 'update-index', '--skip-worktree', '-z', '--stdin', input=b'\0'.join(skip) + b'\0')
        git(checkout, 'fsck', '--strict', '--no-reflogs')
        files.extend((f'{name}/{path.relative_to(checkout).as_posix()}', path, False)
                     for path in sorted(meta.rglob('*')) if path.is_file())
        yield files


def add_evidence(add_project):
    sys.path.insert(0, str(RUNNER))
    import campaign

    receipts = Counter()
    for case in campaign.load_manifest()['cases']:
        setup = campaign.case_setup(case)
        status = campaign.case_status(case)
        selections = []
        if status['state'] == 'measured':
            selections.append((status['log'], status['result'], False))
        archived = setup.get('archived_original')
        if archived and case['protocol'] == 'official' and case['method'] == 'original':
            try:
                _, result = campaign.read_receipt(WORKSPACE / archived, case, setup, archived=True)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                pass
            else:
                selections.append((archived, result, True))
        for name, result, original_archive in selections:
            add_project(name)
            receipts['archived_xlinear' if original_archive else 'local_xlinear'] += 1
            for field, required in (('checkpoint_file', not original_archive or setup['checkpoint_required']),
                                    ('predictions_file', bool(setup['prediction_indices']))):
                if required:
                    artifact = campaign.log_artifact(result, field, WORKSPACE / name, original_archive)
                    add_project(artifact.relative_to(WORKSPACE).as_posix())

    spec = importlib.util.spec_from_file_location('archived_external_evidence', WORKSPACE / BASELINES / 'summarize_external.py')
    external = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(external)
    roots = [WORKSPACE / ARCHIVE / 'dl-full-results' / 'externals', RUNNER.parent / 'results' / 'external']
    completed, _, _ = external.inventory(roots, 2025)
    for entries in completed.values():
        for entry in entries:
            path = entry['path']
            add_project(path.relative_to(WORKSPACE).as_posix())
            receipts['external'] += 1
            if entry['predictions']:
                add_project(path.with_suffix('.predictions.npz').relative_to(WORKSPACE).as_posix())
    for root in roots:
        for path in root.rglob('failures.jsonl'):
            add_project(path.relative_to(WORKSPACE).as_posix())
    return dict(receipts)


def inputs():
    entries = {}

    def add(name, *, expected=None):
        path = checked_path(WORKSPACE, name)
        previous = entries.get(name)
        if previous and previous[1] != expected:
            if expected and previous[1]:
                raise ValueError(f'Conflicting frozen hashes for {name}')
            expected = expected or previous[1]
        entries[name] = path, expected

    add('新方案/README.md')
    for path in RUNNER.rglob('*'):
        if path.is_file() and path.suffix in ('.py', '.json', '.sh', '.md', '.txt') and not path.name.endswith('.local.json'):
            add(path.relative_to(WORKSPACE).as_posix())
    frozen = json.loads((RUNNER / 'campaign_manifest.json').read_text(encoding='utf-8'))
    for path_field, hash_field in (('scope_source', 'scope_sha256'), ('archive_score_source', 'archive_score_sha256')):
        name = frozen[path_field]
        if path_field == 'scope_source' or (WORKSPACE / name).is_file():
            add(name, expected=frozen[hash_field])
    traces = f'{ARCHIVE}/dl-full-data/figure-windows/published_curve_traces.csv'
    if (WORKSPACE / traces).is_file():
        add(traces)
    data_paths = set()
    for setup in frozen['scenarios'].values():
        data_paths.add(setup['data_path'])
        add(setup['data_path'], expected=setup['data_sha256'])
        recipe = setup['recipe'] or f"新方案/repository/{setup['author_script']}"
        add(recipe, expected=setup['recipe_sha256'])
    if len(data_paths) != 17:
        raise ValueError(f'Expected 17 frozen data inputs, found {len(data_paths)}')
    for relative in DEPENDENCIES:
        add(f'{ARCHIVE}/{relative}')
    for path in (WORKSPACE / BASELINES / 'deps').rglob('*'):
        if path.is_file() and path.suffix not in ('.lock', '.pyc'):
            add(path.relative_to(WORKSPACE).as_posix())
    for relative in ('xlinear-fallbacks.json', 'mechanism/runs.jsonl', 'mechanism/summary.json',
                     'mechanism/summary.csv', 'native-author/etth1-ms-96-96-2025.log', 'profiles/do425012-inference.json'):
        name = f'新方案/results/{relative}'
        if (WORKSPACE / name).is_file():
            add(name)
    return entries, sorted(data_paths), add_evidence(add)


class HashingReader:
    def __init__(self, stream):
        self.stream = stream
        self.sha256 = hashlib.sha256()

    def read(self, length):
        content = self.stream.read(length)
        self.sha256.update(content)
        return content


def add_file(bundle, name, source, entries, expected=None, executable=False):
    info = bundle.gettarinfo(str(source), arcname=name)
    info.uid = info.gid = 0
    info.uname = info.gname = ''
    info.mode = 0o444 if name.startswith('xian/') else 0o644
    if executable:
        info.mode |= 0o111
    with source.open('rb') as stream:
        reader = HashingReader(stream)
        bundle.addfile(info, reader)
    sha256 = reader.sha256.hexdigest()
    if expected and sha256 != expected:
        raise ValueError(f'Frozen hash mismatch: {name}')
    entries[name] = {'sha256': sha256, 'bytes': info.size}


def verify(path):
    contents = {}
    manifest = None
    with tarfile.open(path, 'r|gz', bufsize=1024 * 1024) as bundle:
        for entry in bundle:
            if entry.isdir() and entry.name.split('/')[0] == 'xian':
                if entry.mode & 0o222:
                    raise ValueError(f'Writable input directory: {entry.name}')
                continue
            if not entry.isfile():
                raise ValueError(f'Unexpected archive entry: {entry.name}')
            if entry.name == MANIFEST_NAME:
                if manifest is not None:
                    raise ValueError('Duplicate archive manifest')
                with bundle.extractfile(entry) as stream:
                    manifest = json.load(stream)
                continue
            parts = entry.name.split('/')
            if entry.name in contents or parts[0] not in ('新方案', 'xian') or any(p in ('', '.', '..') for p in parts):
                raise ValueError(f'Invalid or duplicate archive path: {entry.name}')
            if parts[0] == 'xian' and entry.mode & 0o222:
                raise ValueError(f'Writable archive input: {entry.name}')
            with bundle.extractfile(entry) as stream:
                contents[entry.name] = {'sha256': hashlib.file_digest(stream, 'sha256').hexdigest(), 'bytes': entry.size}
    if (manifest is None or contents != manifest['files'] or manifest['git_heads'] != REPOS
            or len(set(manifest['frozen_data'])) != 17 or not set(manifest['frozen_data']).issubset(contents)):
        raise ValueError('Archive does not match the migration manifest')
    return manifest


def build(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    inputs_by_name, data, receipts = inputs()
    manifest = {'schema': 1, 'git_heads': REPOS, 'frozen_data': data, 'receipts': receipts, 'files': {}}
    files = manifest['files']
    with tempfile.TemporaryDirectory(dir=path.parent, prefix='build-') as directory:
        partial = Path(directory) / path.name
        with tarfile.open(partial, 'w:gz', compresslevel=1, copybufsize=1024 * 1024) as bundle:
            for repo, head in REPOS.items():
                with pinned_checkout(repo, head, directory) as checkout:
                    for name, source, executable in checkout:
                        _, expected = inputs_by_name.pop(name, (None, None))
                        add_file(bundle, name, source, files, expected, executable)
            for name, (source, expected) in sorted(inputs_by_name.items()):
                add_file(bundle, name, source, files, expected, name.endswith('.sh'))
            xian_dirs = {parent.as_posix() for name in files if name.startswith('xian/')
                         for parent in Path(name).parents if parent != Path('.')}
            for name in sorted(xian_dirs, key=lambda value: (-value.count('/'), value)):
                info = tarfile.TarInfo(name)
                info.type = tarfile.DIRTYPE
                info.mode = 0o555
                bundle.addfile(info)
            encoded = (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
            info = tarfile.TarInfo(MANIFEST_NAME)
            info.mode = 0o644
            info.size = len(encoded)
            bundle.addfile(info, io.BytesIO(encoded))
        if verify(partial) != manifest:
            raise ValueError('Bundle manifest changed during verification')
        checksum = digest(partial)
        partial.replace(path)
    path.with_name(path.name + '.sha256').write_text(f'{checksum}  {path.name}\n', encoding='ascii', newline='\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true', help='check the existing archive without building')
    args = parser.parse_args()
    path = DESTINATION / 'workspace.tar.gz'
    result = verify(path) if args.verify else build(path)
    print(json.dumps({'archive': str(path), 'bytes': path.stat().st_size, 'files': len(result['files']),
                      'frozen_data': len(result['frozen_data']), 'receipts': result['receipts'],
                      'git_heads': result['git_heads']}, ensure_ascii=False))


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    main()
