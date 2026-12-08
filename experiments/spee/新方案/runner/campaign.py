"""Freeze, validate and run the SPEE experiment matrix one training case at a time."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import subprocess
import sys
from zipfile import BadZipFile, ZipFile


RUNNER = Path(__file__).resolve().parent
PROJECT = RUNNER.parent
WORKSPACE = PROJECT.parent
ARCHIVE = WORKSPACE / 'xian'
WORK = ARCHIVE / 'work'
REPO = PROJECT / 'repository'
DATA = WORK / 'dl12-data' / 'dataset'
PEMS = WORK / 'dl-full-data' / 'PEMS'
RESULTS = PROJECT / 'results' / 'xlinear'
FALLBACKS = RESULTS.parent / 'xlinear-fallbacks.json'
LEDGER = RESULTS.parent / 'campaign.jsonl'
MANIFEST = RUNNER / 'campaign_manifest.json'
SCOPE = ARCHIVE / 'outputs' / 'XLinear-全文实验清单.tsv'
ARCHIVED_SCORES = ARCHIVE / 'outputs' / 'XLinear-全文复现实测.csv'
SEEDS = (2025, 2026, 2027)
PHASES = ('pilot', 'official-original', 'official-spee', 'controlled')
ABLATIONS = ('spee-mean', 'spee-logstd', 'spee-constant', 'no-exog-norm')
PILOT = (('425012', 'MS'), ('etth1', 'MS'), ('etth2', 'MS'), ('etth1', 'M'))
ITEM_COUNTS = {'Table 2': 28, 'Table 3': 20, 'Table 4': 28, 'Table 5': 16, 'Table 6': 16,
               'Table 7': 32, 'Table 9': 48, 'Figure 6': 1, 'Figure 7': 20}
FINISHED = {'measured', 'reused'}


def stamp():
    return datetime.now().astimezone().isoformat(timespec='seconds')


def rel(path):
    return path.resolve().relative_to(WORKSPACE).as_posix()


def sha256(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


@lru_cache
def data_digest(path):
    return sha256(path)


def read_table(path, delimiter=','):
    with path.open(encoding='utf-8-sig', newline='') as source:
        return list(csv.DictReader(source, delimiter=delimiter))


def load_author_parser():
    sys.dont_write_bytecode = True
    path = WORK / 'dl-full-training' / 'run_full.py'
    spec = importlib.util.spec_from_file_location('archived_author_configurations', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def scenario(item, group, author_case, activation='sigmoid', batch=None, recipe=None):
    dataset, namespace, script = author_case
    options = vars(namespace).copy()
    mode, lookback, horizon, model = (options[key] for key in ('features', 'seq_len', 'pred_len', 'model'))
    data_path = (PEMS if options['data'] == 'PEMS' else
                 DATA / Path(options['root_path']).relative_to('dataset')) / options['data_path']
    author_batch = options['batch_size']
    if batch is not None:
        options['batch_size'] = batch
    item_label = re.sub(r'\W+', '-', item.lower()).strip('-')
    identifier = f'{item_label}-{dataset}-{mode.lower()}-l{lookback}-h{horizon}-{model.lower()}-{activation}'
    indices = {
        ('Table 4', 'electricity', 96): [0],
        ('Table 5', 'pems03', 96): [2240, 4160],
        ('Figure 5 historical batch 4', 'pems03', 96): [2240, 4160],
        ('Figure 6', 'de', 24): [1680],
    }.get((item, dataset, horizon), [])
    return {
        'scenario_id': identifier, 'item': item, 'group': group, 'dataset': dataset,
        'mode': mode, 'lookback': lookback, 'horizon': horizon, 'model': model, 'activation': activation,
        'batch_override': batch, 'author_batch_size': author_batch, 'args': options,
        'author_script': script if recipe is None else rel(recipe), 'recipe': rel(recipe) if recipe else None,
        'recipe_sha256': sha256(recipe or (REPO / script)),
        'data_path': rel(data_path), 'data_sha256': data_digest(data_path),
        'prediction_indices': indices, 'checkpoint_required': bool(indices),
        'spee_applicable': model != 'XLinear-ES',
    }


def freeze_scenarios():
    author = load_author_parser()
    result = []
    plans = (
        ('Table 2', 'table23', {'electricity', 'weather', 'etth1', 'etth2', 'ettm1', 'ettm2', 'traffic'}),
        ('Table 3', 'table23', {'409215', '425012', 'gtd_n', 'gtd_s', 'crop'}),
        ('Table 4', 'table4', None),
        ('Table 5', 'table5', None),
        ('Table 6', 'lookback512', None),
        ('Table 7', 'ablation', {'etth1', 'ettm1', 'weather', 'gtd_s'}),
    )
    for item, group, datasets in plans:
        for author_case in author.author_cases(REPO, group):
            if datasets is None or author_case[0] in datasets:
                result.append(scenario(item, group, author_case))
    for group in ('table23', 'table4'):
        for author_case in author.author_cases(REPO, group):
            if author_case[0] in {'etth1', 'etth2'}:
                for activation in ('swish', 'tanh', 'softmax'):
                    result.append(scenario('Table 9', group, author_case, activation))
    for author_case in author.author_cases(REPO, 'input-length'):
        if author_case[0] == 'weather' and author_case[1].seq_len != 96:
            result.append(scenario('Figure 7', 'input-length', author_case))
    for item, script in (('Figure 6', 'de_ms.sh'), ('Figure 5 historical batch 4', 'pems03_historical_ms.sh')):
        recipe = RUNNER / 'recipes' / script
        for author_case in author.author_cases(REPO, 'supplemental', recipe):
            if item == 'Figure 6' or author_case[1].pred_len == 96:
                result.append(scenario(item, 'supplemental', author_case, recipe=recipe))
    for author_case in author.author_cases(REPO, 'table4'):
        if author_case[0] == 'weather' and author_case[1].pred_len == 96:
            result.append(scenario('Figure 4', 'table4', author_case, batch=128))
    counts = Counter(row['item'] for row in result)
    assert counts == ITEM_COUNTS | {'Figure 4': 1, 'Figure 5 historical batch 4': 1}, counts
    identifiers = {row['scenario_id'] for row in result}
    assert len(result) == len(identifiers), 'Duplicate scenario identifier'
    return result


def score_key(item, dataset, mode, lookback, horizon, model, activation):
    return item, dataset.lower(), mode, int(lookback), int(horizon), model.lower(), activation


def attach_sources(scenarios):
    scores = {}
    for row in read_table(ARCHIVED_SCORES):
        table = row['table']
        item = f'Table {table}' if table.isdigit() else table
        model, activation = row['model'], 'sigmoid'
        if table == '9':
            model, activation = 'XLinear', model.lower()
        elif table == '7' and model in ('ES', 'GT'):
            model = f'XLinear-{model}'
        key = score_key(item, row['dataset'], row['mode'], row['lookback'], row['horizon'], model, activation)
        scores[key] = row
    for entry in scenarios:
        key = score_key(*(entry[field] for field in ('item', 'dataset', 'mode', 'lookback', 'horizon', 'model', 'activation')))
        row = scores.get(key, {})
        entry['published'] = {metric: float(row[f'published_{metric}']) for metric in ('mse', 'mae', 'nse', 'kge', 'mape')
                              if row.get(f'published_{metric}') not in (None, '', '-')}
        if row.get('original_log'):
            entry['archived_original'] = rel(WORK / row['original_log'])


def make_cases(scenarios):
    cases = []

    def add(entry, protocol, method, seed, phase):
        case_id = f"{entry['scenario_id']}-{protocol}-{method}-s{seed}"
        setup = {name: entry[name] for name in ('scenario_id', 'item', 'group', 'dataset', 'mode', 'lookback',
                                               'horizon', 'model', 'activation')}
        cases.append(dict(setup, case_id=case_id, protocol=protocol, method=method, seed=seed, phase=phase))

    pilots = {key: next(entry for entry in scenarios
                       if (entry['dataset'], entry['mode']) == key and entry['lookback'] == entry['horizon'] == 96
                       and entry['model'] == 'XLinear' and entry['activation'] == 'sigmoid'
                       and entry['item'] in ('Table 2', 'Table 3', 'Table 4')) for key in PILOT}
    for key, entry in pilots.items():
        methods = ('original', 'spee') + (ABLATIONS if key == PILOT[0] else ())
        for seed in SEEDS:
            for method in methods:
                add(entry, 'controlled', method, seed, 'pilot')
    for entry in scenarios:
        add(entry, 'official', 'original', 2025, 'official-original')
    for entry in scenarios:
        if not entry['spee_applicable']:
            continue
        add(entry, 'official', 'spee', 2025, 'official-spee')
    pilot_ids = {row['scenario_id'] for row in pilots.values()}
    for entry in scenarios:
        if not entry['spee_applicable'] or entry['scenario_id'] in pilot_ids:
            continue
        for seed in SEEDS:
            for method in ('original', 'spee'):
                add(entry, 'controlled', method, seed, 'controlled')
    assert len({case['case_id'] for case in cases}) == len(cases), 'Duplicate training case'
    return cases


def planned_hooks():
    profiles = []
    for figure, dataset, mode, batch, lookbacks, horizons in (
        (1, 'electricity', 'MS', 4, (96,), (96, 192, 336, 720)),
        (4, 'weather', 'M', 128, (96,), (96,)),
        (8, 'weather', 'M', 32, (96, 192, 384, 768, 1536), (96,)),
    ):
        for lookback in lookbacks:
            for horizon in horizons:
                for method in ('original', 'spee'):
                    profiles.append(dict(figure=figure, dataset=dataset, mode=mode, lookback=lookback,
                                         horizon=horizon, batch=batch, method=method, seed=2025,
                                         warmup=10, iterations=100))
    return {
        'xlinear_profiles': profiles,
        'figures': {str(figure): description for figure, description in (
            (1, 'Reuse four Table 2 accuracies at their training batches. Profile batch 4 separately.'),
            (2, 'Check architecture. No training or timing.'),
            (3, 'Table 4 Electricity 96→96 and test example 0; external traces have their own receipt.'),
            (4, 'Weather 96→96, batch 128. Accuracy and profile are separate measurements.'),
            (5, 'PEMS03 96→96, examples 2240 and 4160. Keep published B32 and historical B4 separate.'),
            (6, 'Recovered DE 168→24 and example 1680. Checkpoint enables gate trace extraction.'),
            (7, 'Weather lookback sweep. Reuse Table 4 for the four L96 cases.'),
            (8, 'Weather batch 32 training profiles across five lookbacks.'),
        )},
        'external_profiles': {'1': 28, '4': 8, '8': 35},
        'external_accuracy': {'Table 2': 28, 'Table 3': 60, 'Table 5': 32, 'Figure 4': 8},
        'external_examples': {'3': 5, '5': 2},
    }


def freeze():
    rows = read_table(SCOPE, '\t')
    counts = {row['item']: int(row['new_training_configurations'])
              for row in rows if row['item'] in ITEM_COUNTS}
    assert counts == ITEM_COUNTS and sum(counts.values()) == 209, counts
    scenarios = freeze_scenarios()
    attach_sources(scenarios)
    manifest = {'schema': 1, 'scope_source': rel(SCOPE), 'scope_sha256': sha256(SCOPE),
                'archive_score_source': rel(ARCHIVED_SCORES), 'archive_score_sha256': sha256(ARCHIVED_SCORES),
                'scope': rows, 'scenarios': {entry['scenario_id']: entry for entry in scenarios},
                'cases': make_cases(scenarios), 'hooks': planned_hooks()}
    with MANIFEST.open('x', encoding='utf-8') as out:
        json.dump(manifest, out, ensure_ascii=False, indent=2)
        out.write('\n')
    print(f'Frozen {len(scenarios)} settings and {len(manifest["cases"])} training cases at {MANIFEST}')


@lru_cache
def load_manifest():
    with MANIFEST.open(encoding='utf-8') as source:
        manifest = json.load(source)
    if manifest['schema'] != 1:
        raise ValueError('Unsupported campaign manifest schema')
    return manifest


def case_setup(case):
    return load_manifest()['scenarios'][case['scenario_id']]


def valid_number(value):
    return type(value) in (int, float) and math.isfinite(value)


@lru_cache
def current_model_digest():
    digest = hashlib.sha256()
    for name in ('XLinear.py', 'XLinear_GT.py', 'XLinear_ES.py', 'spee.py'):
        path = REPO / 'models' / name
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()


@lru_cache
def fallbacks():
    return json.loads(FALLBACKS.read_text(encoding='utf-8')) if FALLBACKS.is_file() else {}


def execution_options(case):
    split = channel_gate = False
    microbatch = None
    if case['model'] == 'XLinear' and case['activation'] != 'softmax':
        if case['mode'] == 'M' and case['dataset'] in ('traffic', 'electricity'):
            split, microbatch = True, 4
        if case['mode'] == 'MS' and case['dataset'] in ('traffic', 'electricity', 'pems03', 'pems07'):
            channel_gate = True
            if case['dataset'] == 'pems07':
                microbatch = 4
    override = fallbacks().get(case['scenario_id'])
    if override:
        microbatch = override['microbatch_size']
    return split, channel_gate, microbatch


def set_fallback(scenario_id, microbatch, fault_log):
    manifest = load_manifest()
    if scenario_id not in manifest['scenarios']:
        raise ValueError(f'Unknown training scenario: {scenario_id}')
    cases = [case for case in manifest['cases'] if case['scenario_id'] == scenario_id]
    if not any(fault_log.resolve().is_relative_to((RESULTS / case['case_id']).resolve()) for case in cases):
        raise ValueError('The failure log must come from an attempt of the same scenario')
    if fault_log.name != 'runner.log' or not fault_log.is_file():
        raise ValueError('Supply the recorded runner.log from the failed attempt')
    lines = fault_log.read_text(encoding='utf-8', errors='replace').splitlines()
    memory = re.compile(r'CUDA.*out of memory|CUBLAS_STATUS_ALLOC_FAILED|CUDA error: memory allocation', re.I)
    error = next((line.strip() for line in reversed(lines) if memory.search(line)), None)
    if error is None:
        raise ValueError('The attempt does not document a CUDA allocation failure; diagnose host or worker faults separately')
    with gpu_lock():
        fallbacks.cache_clear()
        previous = execution_options(cases[0])[2] or case_setup(cases[0])['args']['batch_size']
        if not 1 <= microbatch < previous:
            raise ValueError(f'Fallback microbatch must be smaller than the current value ({previous})')
        config = dict(fallbacks())
        config[scenario_id] = dict(microbatch_size=microbatch, fault=rel(fault_log), evidence=error[:512], time=stamp())
        temporary = FALLBACKS.with_suffix('.json.partial')
        temporary.write_text(json.dumps(config, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        os.replace(temporary, FALLBACKS)
        fallbacks.cache_clear()
    print(json.dumps({scenario_id: config[scenario_id]}, ensure_ascii=False, indent=2))


def log_artifact(row, key, log, archived):
    if not isinstance(row.get(key), str):
        raise ValueError(f'Required {key} missing')
    path = Path(row[key])
    if os.name != 'nt' and ('\\' in row[key] or PureWindowsPath(row[key]).drive):
        old = PureWindowsPath(row[key])
        parts = old.parts
        if archived:
            if old.is_absolute():
                starts = [i + 2 for i, (leaf, work) in enumerate(zip(parts, parts[1:]))
                          if leaf.casefold() == 'xian' and work.casefold() == 'work']
                if len(starts) != 1:
                    raise ValueError(f'Archived Windows {key} has an unrecognized project root')
                path = WORK.joinpath(*parts[starts[0]:])
            elif parts and parts[0].casefold() == 'work':
                path = WORK.joinpath(*parts[1:])
        elif old.is_absolute():
            if parts[-3:-1] != (log.parent.parent.name, log.parent.name):
                raise ValueError(f'Local Windows {key} differs from the frozen attempt')
            path = log.parent / old.name
    if not path.is_absolute():
        if archived and path.parts and path.parts[0] == 'work':
            path = ARCHIVE / path
        else:
            path = log.parent / path
    allowed = WORK if archived else log.parent
    if not path.resolve().is_relative_to(allowed.resolve()) or not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f'Invalid {key}: {path}')
    return path


def read_receipt(log, case, setup, archived=False):
    if log.suffix != '.jsonl':
        raise ValueError('Archived native log requires an independently checked configuration and data receipt')
    raw = log.read_bytes()
    if not raw.endswith(b'\n'):
        raise ValueError('Missing terminal record')
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) < 3 or rows[0].get('event') != 'start' or rows[-1].get('event') != 'result':
        raise ValueError('Missing start, epochs or final result')
    if sum(row.get('event') == 'result' for row in rows) != 1 or sum(row.get('event') == 'start' for row in rows) != 1:
        raise ValueError('Expected one start and one final result')
    start, result = rows[0], rows[-1]
    fields = {'dataset': case['dataset'], 'horizon': case['horizon'], 'seed': case['seed'],
              'protocol': case['protocol'], 'method': case['method']}
    if not archived or 'group' in start:
        fields.update(group=case['group'], features=case['mode'], input_length=case['lookback'],
                      model=case['model'], activation=case['activation'])
    elif case['activation'] != 'sigmoid' or case['group'] != 'table23':
        raise ValueError('Archived fast-run protocol only validates Table 2/3 sigmoid')
    for row in (start, result):
        if any(str(row.get(name)).lower() != str(value).lower() for name, value in fields.items()):
            raise ValueError('Run identity differs from the frozen case')
    if archived and (case['method'], case['protocol'], case['seed']) != ('original', 'official', 2025):
        raise ValueError('Archive reuse is only allowed for author-protocol originals')
    if start.get('smoke') or start.get('args') != setup['args'] or start.get('data_sha256') != setup['data_sha256']:
        raise ValueError('Smoke, recipe or data fingerprint mismatch')
    if not archived:
        split, channel_gate, microbatch = execution_options(case)
        channel_type = ('associative' if setup['args']['embed_dropout'] == 0 else 'last-channel') if channel_gate else None
        expected = {'device': 'cuda', 'tf32': False, 'recipe_sha256': setup['recipe_sha256'],
                    'model_sha256': current_model_digest(), 'spee_mode': case['method'],
                    'cuda_graph': microbatch is None, 'microbatch_size': microbatch,
                    'split_multivariate_gates': True if split else None, 'ms_efficient_channel_gate': channel_type}
        if any(row.get(name) != value for name, value in expected.items() for row in (start, result)):
            raise ValueError('Local run source fingerprint, precision or method differs from the expected setup')
    if start.get('batch_size') != setup['args']['batch_size'] or start.get('max_epochs') != setup['args']['train_epochs']:
        raise ValueError('Batch or epoch budget differs from the frozen recipe')
    for name in ('train', 'val', 'test'):
        windows, batches = start.get(f'{name}_windows'), start.get(f'{name}_batches')
        if type(windows) is not int or type(batches) is not int or batches <= 0 or windows // start['batch_size'] != batches:
            raise ValueError(f'{name} window count and batch count disagree')
        if not archived:
            actual = start['window_layout'][name]
            channels = setup['args']['enc_in']
            expected = [[windows, case['lookback'], channels], [windows, case['horizon'], channels if case['mode'] == 'M' else 1]]
            if actual != expected or result.get('window_layout') != start['window_layout']:
                raise ValueError(f'{name} windows disagree with the frozen task shape')
    epochs, batches = result.get('epochs'), start['train_batches']
    all_epochs = [row for row in rows if row.get('event') == 'epoch']
    if (type(epochs) is not int or not 1 <= epochs <= start['max_epochs'] or len(all_epochs) != epochs
            or result.get('updates') != epochs * batches or
            any(row.get('epoch') != epoch or row.get('updates') != epoch * batches
                or not valid_number(row.get('train_mse')) or not valid_number(row.get('val_mse'))
                for epoch, row in enumerate(all_epochs, 1))):
        raise ValueError('Epoch sequence or optimizer updates are incomplete')
    if case['protocol'] == 'controlled' and epochs != start['max_epochs']:
        raise ValueError('Controlled training ended before its full budget')
    if case['protocol'] == 'official' and epochs < start['max_epochs']:
        if epochs - result.get('best_epoch', 0) != setup['args']['patience']:
            raise ValueError('Early termination does not match the author patience')
    best = min(all_epochs, key=lambda row: (row['val_mse'], -row['epoch']))
    if (result.get('best_epoch') != best['epoch'] or not valid_number(result.get('best_val_mse'))
            or not math.isclose(result['best_val_mse'], best['val_mse'], abs_tol=1e-10)):
        raise ValueError('Selected checkpoint is not the minimum validation MSE')
    metrics = ['mse', 'mae'] + (['nse', 'kge', 'mape'] if setup['item'] == 'Table 3' else [])
    if any(not valid_number(result.get(f'test_{metric}')) for metric in metrics):
        raise ValueError('Required finite test metrics are missing')
    if type(result.get('params')) is not int or result['params'] <= 0:
        raise ValueError('Missing parameter count')
    if setup['checkpoint_required'] or not archived:
        path = log_artifact(result, 'checkpoint_file', log, archived)
        try:
            with ZipFile(path) as checkpoint:
                names = checkpoint.namelist()
                if not any(name.endswith('/data.pkl') for name in names) or not any('/data/' in name for name in names):
                    raise ValueError('Checkpoint is missing state data')
        except BadZipFile as error:
            raise ValueError('Checkpoint is not a complete PyTorch archive') from error
    if setup['prediction_indices']:
        import numpy as np
        path = log_artifact(result, 'predictions_file', log, archived)
        with np.load(path, allow_pickle=False) as predictions:
            indices = setup['prediction_indices']
            if predictions['test_indices'].tolist() != indices or indices[-1] >= start['test_batches'] * start['batch_size']:
                raise ValueError('Saved prediction windows differ from the expected examples')
            for field, width in (('history', case['lookback']), ('predictions', case['horizon']),
                                 ('targets', case['horizon'])):
                values = predictions[field]
                if values.shape != (len(indices), width) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid shape or values in saved {field}')
    return start, result


def case_status(case):
    setup = case_setup(case)
    directory = RESULTS / case['case_id']
    reasons = []
    accepted = []
    for log in sorted(directory.rglob('*.jsonl')):
        try:
            start, result = read_receipt(log, case, setup)
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
            reasons.append(f'{log.name}: {error}')
        else:
            accepted.append(dict(state='measured', log=rel(log), start=start, result=result))
    if len(accepted) == 1:
        return accepted[0]
    if len(accepted) > 1:
        return dict(state='ambiguous', reason='Multiple valid receipts for one case')
    archived = setup.get('archived_original')
    if archived and case['protocol'] == 'official' and case['method'] == 'original':
        log = WORKSPACE / archived
        try:
            start, result = read_receipt(log, case, setup, archived=True)
        except (ValueError, OSError, KeyError, TypeError, AttributeError) as error:
            reasons.append(f'Archive: {error}')
        else:
            return dict(state='reused', log=archived, start=start, result=result)
    attempted = directory.is_dir() and any(directory.iterdir())
    return dict(state='needs-retry' if attempted else 'pending',
                reason='; '.join(reasons) if reasons else ('No valid receipt in the attempt directory' if attempted else ''))


def pair_discrepancies(rows):
    starts = ('args', 'data_sha256', 'window_layout', 'batch_size', 'train_batches', 'val_batches', 'test_batches',
              'max_epochs', 'model_sha256', 'recipe_sha256', 'device', 'hardware', 'torch_version', 'tf32',
              'cuda_graph', 'implementation', 'optimizer', 'optimizer_variant', 'adam_betas', 'microbatch_size',
              'checkpoint_activations', 'split_multivariate_gates', 'variate_output_tail', 'ms_efficient_channel_gate')
    groups = {}
    for row in rows:
        if row['protocol'] == 'controlled' and row['state'] in FINISHED:
            groups.setdefault(row['scenario_id'], []).append(row)
    issues = []
    for group in groups.values():
        anchor = group[0]
        for candidate in group[1:]:
            if candidate['case_id'] == anchor['case_id']:
                continue
            differences = [field for field in starts if anchor['start'].get(field) != candidate['start'].get(field)]
            if anchor['result']['updates'] != candidate['result']['updates']:
                differences.append('updates')
            if differences:
                issues.append(dict(anchor=anchor['case_id'], candidate=candidate['case_id'], fields=differences))
    return issues


def command(case, output):
    setup = case_setup(case)
    args = [sys.executable, '-B', '-u', str(RUNNER / 'run_spee.py'), '--repo', str(REPO),
            '--data-root', str(DATA), '--pems-root', str(PEMS), '--output', str(output),
            '--datasets', case['dataset'], '--input-lengths', str(case['lookback']), '--horizons', str(case['horizon']),
            '--models', case['model'], '--protocol', case['protocol'], '--methods', case['method'],
            '--seeds', str(case['seed']), '--activation', case['activation'], '--device', 'cuda']
    if setup['recipe']:
        args.extend(['--recipe', str(WORKSPACE / setup['recipe'])])
    else:
        args.extend(['--group', case['group']])
    if setup['batch_override'] is not None:
        args.extend(['--batch-size', str(setup['batch_override'])])
    args.append('--save-checkpoint')
    if setup['prediction_indices']:
        args.extend(['--prediction-indices', *map(str, setup['prediction_indices'])])
    split, channel_gate, microbatch = execution_options(case)
    if split:
        args.append('--split-multivariate-gates')
    if channel_gate:
        args.append('--ms-efficient-channel-gate')
    if microbatch is not None:
        args.extend(['--microbatch-size', str(microbatch)])
    return args


@contextmanager
def gpu_lock():
    path = RESULTS.parent / 'single-gpu.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as lock:
        if sys.platform == 'win32':
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def log_event(event, case, **fields):
    entry = dict(time=stamp(), event=event, case_id=case['case_id'], **fields)
    with LEDGER.open('a', encoding='utf-8') as stream:
        print(json.dumps(entry, ensure_ascii=False), file=stream)
    print(json.dumps(entry, ensure_ascii=False), flush=True)


def complete_lines(path):
    if not path.is_file():
        return []
    records = []
    for line in path.read_bytes().splitlines(keepends=True):
        if line.endswith(b'\n'):
            records.append(json.loads(line))
    return records


def open_attempts():
    open_launches = {}
    for row in complete_lines(LEDGER):
        if row['event'] == 'start':
            open_launches[row['case_id']] = {key: row[key] for key in ('case_id', 'time', 'attempt')}
        elif row['event'] == 'finish':
            open_launches.pop(row['case_id'], None)
    for row in open_launches.values():
        directory = WORKSPACE / row['attempt']
        logs = sorted(directory.glob('*.jsonl'))
        if logs:
            records = complete_lines(logs[-1])
            if records:
                last = records[-1]
                row['last_logged'] = {key: last[key] for key in ('event', 'epoch', 'updates', 'train_mse', 'val_mse') if key in last}
    return open_launches


def run(cases, limit, continue_on_error, *, resume_epochs=False):
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1')
    failures = []
    launched = 0
    with gpu_lock():
        for case in cases:
            existing = case_status(case)
            if existing['state'] in FINISHED:
                continue
            if existing['state'] == 'ambiguous':
                failures.append(case['case_id'])
                continue
            setup = case_setup(case)
            recipe = (WORKSPACE / setup['recipe']) if setup['recipe'] else (REPO / setup['author_script'])
            if data_digest(WORKSPACE / setup['data_path']) != setup['data_sha256'] or sha256(recipe) != setup['recipe_sha256']:
                failures.append(case['case_id'])
                log_event('blocked', case, reason='Data or author recipe changed since the freeze')
                if not continue_on_error:
                    break
                continue
            directory = RESULTS / case['case_id']
            token = json.dumps(dict(options=execution_options(case), model=current_model_digest(),
                                    gpu=environment.get('CUDA_VISIBLE_DEVICES')), sort_keys=True)
            attempt = None
            if resume_epochs:
                for candidate in reversed(sorted(directory.glob('attempt-*'))):
                    marker = candidate / 'epoch-resume.json'
                    if marker.is_file() and marker.read_text(encoding='utf-8') == token:
                        attempt = candidate
                        break
            if attempt is None:
                attempt = directory / datetime.now().strftime('attempt-%Y%m%d-%H%M%S-%f')
                attempt.mkdir(parents=True, exist_ok=False)
                if resume_epochs:
                    (attempt / 'epoch-resume.json').write_text(token, encoding='utf-8')
            invocation = command(case, attempt)
            if resume_epochs:
                invocation.append('--resume-epochs')
            log_event('start', case, attempt=rel(attempt), command=invocation)
            with (attempt / 'runner.log').open('a' if resume_epochs else 'x', encoding='utf-8') as stream:
                completed = subprocess.run(invocation, cwd=PROJECT, env=environment, stdout=stream, stderr=subprocess.STDOUT)
            receipt = case_status(case)
            log_event('finish', case, returncode=completed.returncode, state=receipt['state'],
                      log=receipt.get('log'), reason=receipt.get('reason'))
            launched += 1
            if completed.returncode != 0 or receipt['state'] not in FINISHED:
                failures.append(case['case_id'])
                if not continue_on_error:
                    break
            if limit and launched >= limit:
                break
    if failures:
        raise SystemExit(f'{len(failures)} case(s) need inspection: {", ".join(failures)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'plan', 'status', 'run', 'hooks', 'set-fallback'))
    parser.add_argument('--phase', choices=(*PHASES, 'all'), default='all')
    parser.add_argument('--case', nargs='+', help='Exact frozen training case IDs')
    parser.add_argument('--limit', type=int, help='Maximum number of new launches')
    parser.add_argument('--continue-on-error', action='store_true')
    parser.add_argument('--json', action='store_true', help='Print detailed machine-readable status')
    parser.add_argument('--require-complete', action='store_true', help='Fail if the selected cases lack valid receipts')
    parser.add_argument('--scenario', help='Frozen scenario ID for a shared memory fallback')
    parser.add_argument('--microbatch-size', type=int, help='Smaller microbatch, preserving the effective batch')
    parser.add_argument('--fault-log', type=Path, help='Recorded runner.log of a failed attempt in this scenario')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.action == 'freeze':
        freeze()
        return
    if args.action == 'set-fallback':
        if not args.scenario or not args.microbatch_size or args.fault_log is None:
            parser.error('set-fallback needs --scenario, --microbatch-size and --fault-log')
        set_fallback(args.scenario, args.microbatch_size, args.fault_log)
        return
    manifest = load_manifest()
    if args.action == 'hooks':
        print(json.dumps(manifest['hooks'], ensure_ascii=False, indent=2))
        return
    cases = [case for case in manifest['cases'] if (args.phase == 'all' or case['phase'] == args.phase)
             and (not args.case or case['case_id'] in args.case)]
    if not cases or (args.case and {case['case_id'] for case in cases} != set(args.case)):
        parser.error('No matching cases or one or more unknown case IDs')
    if args.action == 'plan':
        for case in cases:
            path = RESULTS / case['case_id'] / 'new-attempt'
            print(f"{case['phase']}\t{case['case_id']}\t{subprocess.list2cmdline(command(case, path))}")
        return
    if args.action == 'run':
        run(cases, args.limit, args.continue_on_error)
        return
    active = open_attempts()
    results = [dict(case, **case_status(case)) for case in cases]
    for row in results:
        attempt = active.get(row['case_id'])
        if attempt and row['state'] not in FINISHED:
            row['state'] = 'awaiting-finish'
            row['attempt'] = attempt
    counts = Counter(row['state'] for row in results)
    issues = pair_discrepancies(results)
    summary = {'counts': counts, 'pair_discrepancies': issues}
    summary['open_attempts'] = [row['attempt'] for row in results if row['state'] == 'awaiting-finish']
    if args.json:
        summary['cases'] = results
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.require_complete and (issues or any(row['state'] not in FINISHED for row in results)):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
