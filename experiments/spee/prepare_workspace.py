"""Provision the isolated SPEE workspace from pinned Git sources and verified data."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


WORKSPACE = Path(__file__).resolve().parent
WORK = WORKSPACE / 'xian' / 'work'
RUNNER = WORKSPACE / '新方案' / 'runner'
BASELINES = WORK / 'dl-full-baselines'
SOURCES = {
    '新方案/repository': (None, 'f4fd11240cfa6002e38751c20f63082f3e701e29'),
    'xian/work/github-submit': (None, '4a8c5cbfeb3b68eb2646a4ee975c3b85a0284dde'),
    'xian/work/dl-full-baselines/Time-Series-Library': (
        'https://github.com/thuml/Time-Series-Library.git', '4e938a1767106324dd753b2a44832bf870a0252e'),
    'xian/work/dl-full-baselines/RTSF': (
        'https://github.com/plumprc/RTSF.git', '0fec00104f754f4fbf795b9b4da5fa2459b32e76'),
    'xian/work/dl-full-baselines/PatchTST-upstream': (
        'https://github.com/yuqinie98/PatchTST.git', '204c21efe0b39603ad6e2ca640ef5896646ab1a9'),
}


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git(repo, *args):
    return subprocess.check_output(['git', '-C', str(repo), *args]).decode('utf-8').strip()


def prepare_source(target, origin, revision, byte_signatures):
    if target.exists():
        if not (target / '.git').is_dir() or git(target, 'rev-parse', 'HEAD') != revision:
            raise ValueError(f'{target.name} already exists with a different source revision')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.source-') as parent:
        checkout = Path(parent) / 'checkout'
        checkout.mkdir()
        git(checkout, 'init', '--quiet', '--template=')
        git(checkout, 'config', 'core.autocrlf', 'false')
        git(checkout, 'fetch', '--quiet', '--depth=1', '--no-tags', str(origin), revision)
        if byte_signatures:
            attrs = checkout / '.git' / 'info' / 'attributes'
            attrs.parent.mkdir(exist_ok=True)
            rules = []
            for relative, expected in byte_signatures.items():
                blob = subprocess.check_output(['git', '-C', str(checkout), 'show', f'FETCH_HEAD:{relative}'])
                lf = blob.replace(b'\r\n', b'\n')
                crlf = lf.replace(b'\n', b'\r\n')
                if hashlib.sha256(lf).hexdigest() == expected:
                    rules.append(f'{relative} text eol=lf')
                elif hashlib.sha256(crlf).hexdigest() == expected:
                    rules.append(f'{relative} text eol=crlf')
                else:
                    raise ValueError(f'Pinned source bytes differ for {relative}')
            attrs.write_text('\n'.join(rules) + '\n', encoding='utf-8', newline='\n')
        git(checkout, 'checkout', '--quiet', '--detach', 'FETCH_HEAD')
        for relative, expected in byte_signatures.items():
            if sha256(checkout / relative) != expected:
                raise ValueError(f'Checkout did not preserve the frozen bytes for {relative}')
        checkout.rename(target)


def prepare_data(input_root, expected):
    for relative, fingerprint in expected.items():
        target = WORKSPACE / relative
        if target.is_file() and sha256(target) == fingerprint:
            continue
        source = input_root / relative
        if not source.is_file() or sha256(source) != fingerprint:
            raise ValueError(f'Missing or incorrect data bytes for {relative}')
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix='.dataset-') as parent:
            temporary = Path(parent) / target.name
            shutil.copyfile(source, temporary)
            if sha256(temporary) != fingerprint:
                raise ValueError(f'Data changed during copy for {relative}')
            temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, help='directory containing the frozen xian/work data paths')
    parser.add_argument('--course-source', type=Path, help='override the enclosing course repository')
    parser.add_argument('--source-cache', type=Path, help='offline folder with the three pinned comparator repositories')
    parser.add_argument('--check', action='store_true', help='verify a provisioned workspace')
    args = parser.parse_args()
    if not args.input_root and not args.check:
        parser.error('--input-root is required for provisioning')
    manifest = json.loads((RUNNER / 'campaign_manifest.json').read_text(encoding='utf-8'))
    expected = {case['data_path']: case['data_sha256'] for case in manifest['scenarios'].values()}
    recipes = {case['author_script']: case['recipe_sha256'] for case in manifest['scenarios'].values() if not case['recipe']}
    signatures = json.loads((WORKSPACE / 'model-byte-signatures.json').read_text(encoding='utf-8'))
    supplements = {case['recipe']: case['recipe_sha256'] for case in manifest['scenarios'].values() if case['recipe']}
    published = {manifest['scope_source']: manifest['scope_sha256'], **supplements}
    if len(expected) != 17:
        raise ValueError('Expected exactly 17 frozen data paths')
    if not args.check:
        course = args.course_source or Path(git(WORKSPACE, 'rev-parse', '--show-toplevel'))
        for relative, (url, revision) in SOURCES.items():
            target = WORKSPACE / relative
            origin = (args.source_cache / target.name if args.source_cache and url else url) or course
            prepare_source(target, origin, revision, {**recipes, **signatures} if target.name == 'repository' else {})
        prepare_data(args.input_root, expected)
    for relative, (_, revision) in SOURCES.items():
        repo = WORKSPACE / relative
        if not (repo / '.git').is_dir() or git(repo, 'rev-parse', 'HEAD') != revision:
            raise ValueError(f'Pinned repository missing or incorrect: {relative}')
    published.update({f'新方案/repository/{path}': value for path, value in {**recipes, **signatures}.items()})
    for relative, fingerprint in {**published, **expected}.items():
        if not (WORKSPACE / relative).is_file() or sha256(WORKSPACE / relative) != fingerprint:
            raise ValueError(f'Frozen input missing or incorrect: {relative}')
    print(f'Verified {len(expected)} data files and {len(SOURCES)} pinned source repositories')


if __name__ == '__main__':
    main()
