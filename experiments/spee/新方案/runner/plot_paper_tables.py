"""Export Tables 2–9 and Figures 1, 4, 7, 8 from verified evidence without training."""

import argparse
from collections import Counter, defaultdict
import csv
import importlib.util
import json
from math import isfinite
from pathlib import Path
import statistics

import campaign
import profile_spee


AUDIT = campaign.WORK / 'dl-full-audit'
TARGET = campaign.PROJECT / 'reports' / 'paper-tables'
EXTERNAL = (campaign.WORK / 'dl-full-results' / 'externals', campaign.PROJECT / 'results' / 'external')
HORIZONS = (96, 192, 336, 720)
LOOKBACKS = {7: (48, 72, 96, 144, 192, 336), 8: (96, 192, 384, 768, 1536)}
METRICS = ('mse', 'mae', 'nse', 'kge', 'mape')
CORE_MODELS = ('XLinear', 'SPEE')
DATASETS = ('Electricity', 'Weather', 'ETTh1', 'ETTh2', 'ETTm1', 'ETTm2', 'Traffic')
TABLE_EXPECTED = {
    '2': (280, 28, 28, 28, 28), '3': (80, 20, 20, 20, 60),
    '4': (280, 28, 28, 28, 0), '5': (48, 16, 16, 16, 32),
    '6': (48, 16, 16, 16, 0), '7': (48, 48, 32, 32, 0),
    '8': (56, 7, 7, 7, 0), '9': (64, 64, 64, 64, 0),
}
FIGURE_EXPECTED = {1: 36, 4: 10, 7: 48, 8: 45}


def number(value):
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if isfinite(result) else None


def dump_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_external():
    path = campaign.WORK / 'dl-full-baselines' / 'summarize_external.py'
    spec = importlib.util.spec_from_file_location('archived_external_evidence', path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    completed, failures, _ = audit.inventory(EXTERNAL, 2025)
    return audit, completed, failures


def external_result(inventory, group, dataset, mode, lookback, horizon, model, data_hash=None, batch=None):
    audit, completed, failures = inventory
    key = audit.case_key(group, dataset, model, lookback, horizon)
    matches = audit.matches(completed.get(key, []), mode, batch)
    if data_hash is not None:
        matches = [entry for entry in matches if entry['record'].get('data_sha256') == data_hash]
    verified = [entry for entry in matches if external_provenance(entry['record'], group)]
    if verified:
        entry = verified[0]
        return 'measured-reconstruction', entry['record'], campaign.rel(entry['path'])
    if completed.get(key):
        return 'protocol-mismatch', {}, campaign.rel(completed[key][0]['path'])
    if failures.get(key):
        return 'failed', {}, failures[key][-1].get('log')
    return 'pending', {}, None


def external_provenance(record, group):
    config = record.get('effective_config', {})
    if (record.get('reconstruction') is not True or record.get('device') != 'cuda'
            or not all(record.get(field) for field in ('repo_commit', 'architecture_recipe', 'author_recipe',
                                                        'torch_version'))
            or (config.get('seq_len'), config.get('pred_len'), config.get('features')) !=
               (record.get('seq_len'), record.get('horizon'), record.get('features'))):
        return False
    if group in ('figure1', 'figure4', 'figure8'):
        values = [number(record.get(field)) for field in
                  ('training_ms_per_iter', 'peak_allocated_gb', 'peak_reserved_gb')]
        return (bool(record.get('hardware'))
                and record.get('performance_scope') == 'FP32 H2D and training step including DataLoader iteration; no validation'
                and record.get('microbatch_size') is None and not record.get('cuda_graph')
                and all(value is not None and value > 0 for value in values) and values[2] >= values[1])
    metrics = METRICS if group == 'table3' else METRICS[:2]
    return (type(record.get('test_windows')) is int and record['test_windows'] > 0
            and all(number(record.get(f'test_{metric}')) is not None for metric in metrics))


def scenario_key(item, dataset, mode, lookback, horizon, model, activation='sigmoid'):
    return item, dataset.lower(), mode, int(lookback), int(horizon), model, activation


def index_scenarios(manifest):
    return {scenario_key(row['item'], row['dataset'], row['mode'], row['lookback'], row['horizon'],
                         row['model'], row['activation']): row for row in manifest['scenarios'].values()}


def index_receipts(manifest, *, controlled=True, wanted=None):
    return index_case_statuses(dict(case, **campaign.case_status(case)) for case in manifest['cases']
                               if (wanted is None or case['scenario_id'] in wanted)
                               and (controlled or case['protocol'] == 'official')
                               and case['method'] in ('original', 'spee'))


def index_case_statuses(cases):
    by_case = defaultdict(dict)
    for case in cases:
        if case['method'] not in ('original', 'spee'):
            continue
        path = (case['protocol'], case['method'], case['seed'])
        by_case[case['scenario_id']][path] = case
    return by_case


def official(index, scenario, method):
    row = index.get(scenario['scenario_id'], {}).get(('official', method, 2025))
    if row is None:
        return 'not-applicable', {}, None
    if row['state'] not in campaign.FINISHED:
        return row['state'], {}, None
    return row['state'], row['result'], row['log']


def add_metrics(target, label, packet):
    status, results, log = packet
    target[f'{label}_status'] = status
    for metric in METRICS:
        target[f'{label}_{metric}'] = number(results.get(f'test_{metric}'))
    target[f'{label}_log'] = log


def paper_fields(target, values, source):
    actual = []
    malformed = False
    for metric in METRICS:
        literal = values.get(metric)
        if literal in (None, ''):
            continue
        parsed = number(literal)
        target[f'paper_{metric}'] = parsed
        if parsed is None:
            target[f'paper_{metric}_literal'] = literal
            malformed |= literal != '-'
        actual.append(parsed)
    target['paper_status'] = ('malformed' if malformed else 'complete' if actual and None not in actual
                              else 'partial' if any(value is not None for value in actual) else 'unreported')
    target['paper_source'] = source
    return target


def controlled_fields(target, index, settings):
    target['controlled_required_seeds'] = len(campaign.SEEDS)
    for method in ('original', 'spee', 'delta'):
        for metric in METRICS:
            for statistic in ('mean', 'sd'):
                target[f'controlled_{method}_{metric}_{statistic}'] = None
    if not settings or not all(setting['spee_applicable'] for setting in settings):
        target['controlled_status'] = 'not-applicable'
        return
    per_setting = [index.get(setting['scenario_id'], {}) for setting in settings]
    available = [seed for seed in campaign.SEEDS if all(
        trials.get(('controlled', method, seed), {}).get('state') in campaign.FINISHED
        for trials in per_setting for method in ('original', 'spee'))]
    target['controlled_paired_seeds'] = ','.join(map(str, available))
    mismatches = [issue for trials in per_setting for issue in campaign.pair_discrepancies(trials.values())]
    if mismatches or tuple(available) != campaign.SEEDS:
        target['controlled_status'] = 'protocol-mismatch' if mismatches else 'partial' if available else 'pending'
        return
    target['controlled_status'] = 'complete'
    for metric in METRICS:
        original, spee = [], []
        for method, collection in (('original', original), ('spee', spee)):
            values = [[number(trials['controlled', method, seed]['result'].get(f'test_{metric}'))
                       for trials in per_setting] for seed in available]
            if all(None not in group for group in values):
                collection.extend(statistics.mean(group) for group in values)
                target[f'controlled_{method}_{metric}_mean'] = statistics.mean(collection)
                target[f'controlled_{method}_{metric}_sd'] = statistics.stdev(collection)
        if original and spee:
            delta = [after - before for before, after in zip(original, spee, strict=True)]
            target[f'controlled_delta_{metric}_mean'] = statistics.mean(delta)
            target[f'controlled_delta_{metric}_sd'] = statistics.stdev(delta)
    for method in ('original', 'spee'):
        target[f'controlled_{method}_logs'] = ';'.join(trials['controlled', method, seed]['log']
                                                       for trials in per_setting for seed in available)


def resolve_table(setting_index, row):
    table, dataset, mode, lookback, horizon, model = (row[key] for key in (
        'table', 'dataset', 'mode', 'lookback', 'horizon', 'model'))
    item, activation = f'Table {table}', 'sigmoid'
    main = ('Table 3' if dataset.lower() in {'425012', '409215', 'gtd_s', 'gtd_n', 'crop'} else 'Table 2') if mode == 'MS' else 'Table 4'
    if table == '9':
        model, activation = 'XLinear', model.lower()
        item = main if activation == 'sigmoid' else item
    elif table == '7':
        if model == 'XLinear':
            item = main
        else:
            model = f'XLinear-{model}'
    return setting_index.get(scenario_key(item, dataset, mode, lookback, horizon, model, activation))


def aggregate_official(target, index, settings, method):
    packets = [official(index, setting, method) for setting in settings]
    sources = [log for _, _, log in packets if log]
    status = ('measured' if all(item[0] == 'measured' for item in packets) else 'reused') if len(sources) == 4 else (
        'partial' if sources else 'pending')
    for name in ('mse', 'mae'):
        series = [number(values.get(f'test_{name}')) for _, values, _ in packets]
        if len(series) == 4 and None not in series:
            target[f'official_{method}_{name}'] = statistics.mean(series)
    target[f'official_{method}_status'] = status
    target[f'official_{method}_log'] = ';'.join(sources)
    target[f'official_{method}_source_horizons'] = len(sources)


def tables(setting_index, receipts, externals, references):
    rows = []
    for reference in references:
        table, dataset, mode, lookback, horizon, model = (reference[key] for key in (
            'table', 'dataset', 'mode', 'lookback', 'horizon', 'model'))
        row = paper_fields(dict(table=table, dataset=dataset, mode=mode, lookback=lookback, horizon=horizon, model=model),
                           reference, 'xian/work/dl-full-audit/published_scores.tsv')
        setting = resolve_table(setting_index, reference)
        if setting:
            row['scenario_id'] = setting['scenario_id']
            for method in ('original', 'spee'):
                add_metrics(row, f'official_{method}', official(receipts, setting, method))
            controlled_fields(row, receipts, [setting])
        else:
            group = f'table{table}'
            planned = model in externals[0].TABLES.get(group, (None, ()))[1]
            if planned:
                base = setting_index[scenario_key(f'Table {table}', dataset, mode, lookback, horizon, 'XLinear')]
                add_metrics(row, 'external_comparator', external_result(
                    externals, group, dataset, mode, int(lookback), int(horizon), model, base['data_sha256'],
                    base['args']['batch_size']))
            else:
                row['external_comparator_status'] = 'reference-only'
        rows.append(row)
    for reference in campaign.read_table(AUDIT / 'published_table8.tsv', '\t'):
        for dataset in DATASETS:
            model = reference['model']
            row = paper_fields(dict(table='8', dataset=dataset, mode='M', lookback=96, horizon='mean(96,192,336,720)', model=model),
                               {metric: reference[f'{dataset} {metric.upper()}'] for metric in ('mse', 'mae')},
                               reference['score_source'])
            if model == 'XLinear':
                settings = [setting_index[scenario_key('Table 4', dataset, 'M', 96, horizon, 'XLinear')]
                            for horizon in HORIZONS]
                for method in ('original', 'spee'):
                    aggregate_official(row, receipts, settings, method)
                controlled_fields(row, receipts, settings)
            else:
                row['external_comparator_status'] = 'reference-only'
            rows.append(row)
    return sorted(rows, key=lambda row: int(row['table']))


def table_coverage(rows):
    for table in map(str, range(2, 10)):
        selected = [row for row in rows if row['table'] == table]
        summary = dict(table=table, display_rows=len(selected))
        for source in ('paper', 'official_original', 'official_spee', 'controlled', 'external_comparator'):
            for status, count in Counter(row.get(f'{source}_status', 'not-listed') for row in selected).items():
                summary[f'{source}_{status}'] = count
        yield summary


def full_series_rows(manifest, receipts):
    for setting in manifest['scenarios'].values():
        if not setting['spee_applicable']:
            continue
        row = {key: setting[key] for key in ('scenario_id', 'item', 'dataset', 'mode', 'lookback', 'horizon',
                                            'model', 'activation', 'data_sha256', 'recipe_sha256')}
        controlled_fields(row, receipts, [setting])
        yield row


def profile_fields(target, status, record, source):
    time = number(record.get('training_ms_per_iter'))
    allocated = number(record.get('peak_allocated_gb'))
    reserved = number(record.get('peak_reserved_gb'))
    if record and (time is None or time <= 0 or allocated is None or allocated <= 0):
        status, time, allocated, reserved = 'invalid-profile', None, None, None
    target['profile_status'] = status
    target['profile_log'] = source
    target['profile_hardware'] = record.get('hardware') or record.get('device')
    target['profile_torch_version'] = record.get('torch_version')
    target['profile_scope'] = record.get('performance_scope')
    target['training_ms_per_iter'] = time
    target['peak_allocated_gb'] = allocated
    target['peak_reserved_gb'] = reserved


def local_profiles(manifest, selected):
    verified = {}
    for case in manifest['hooks']['xlinear_profiles']:
        if case['figure'] not in selected:
            continue
        setup = profile_spee.setup_for(case, manifest)
        path = profile_spee.receipt_path(case)
        expected = dict(case, data_sha256=setup['data_sha256'], recipe_sha256=setup['recipe_sha256'],
                        model_sha256=campaign.current_model_digest(), performance_scope=profile_spee.SCOPE)
        if profile_spee.valid_receipt(path, expected):
            key = (case['figure'], case['lookback'], case['horizon'], case['method'])
            verified[key] = ('measured', json.loads(path.read_text(encoding='utf-8')), campaign.rel(path))
    return verified


def figure_rows(figure, settings, receipts, externals, local, references):
    if figure == 7:
        for model, method in zip(CORE_MODELS, ('original', 'spee'), strict=True):
            for horizon in HORIZONS:
                for lookback in LOOKBACKS[7]:
                    item = 'Table 4' if lookback == 96 else 'Figure 7'
                    setting = settings[scenario_key(item, 'weather', 'M', lookback, horizon, 'XLinear')]
                    status, values, log = official(receipts, setting, method)
                    yield dict(figure=figure, model=model, lookback=lookback, horizon=horizon, accuracy_status=status,
                               test_mse=number(values.get('test_mse')), accuracy_log=log, accuracy_source=item)
        return
    dataset, mode, looks, horizons, batch, comparison = externals[0].PROFILES[f'figure{figure}']
    for model in (*CORE_MODELS, *comparison):
        for lookback in looks:
            for horizon in horizons:
                row = dict(figure=figure, model=model, lookback=lookback, horizon=horizon, profile_batch=batch)
                item = 'Table 2' if figure == 1 else 'Figure 4' if figure == 4 else 'Table 4'
                setting = settings[scenario_key(item, dataset, mode, 96, horizon, 'XLinear')]
                if model in CORE_MODELS:
                    method = 'original' if model == 'XLinear' else 'spee'
                    profile_fields(row, *local.get((figure, lookback, horizon, method), ('pending', {}, None)))
                    if figure in (1, 4):
                        status, values, log = official(receipts, setting, method)
                        row.update(accuracy_status=status, test_mse=number(values.get('test_mse')),
                                   accuracy_log=log, accuracy_batch=setting['args']['batch_size'],
                                   accuracy_hardware=values.get('hardware'))
                else:
                    profile_fields(row, *external_result(externals, f'figure{figure}', dataset, mode, lookback,
                                                         horizon, model, setting['data_sha256'], batch))
                    if figure in (1, 4):
                        group = 'table2' if figure == 1 else 'figure4-accuracy'
                        expected = figure == 4 or model == 'TimeMixer'
                        status, values, log = external_result(externals, group, dataset, mode, lookback, horizon, model,
                                                              setting['data_sha256'], setting['args']['batch_size']) if expected else (
                                                                  'reference-only', {}, None)
                        row.update(accuracy_status=status, test_mse=number(values.get('test_mse')), accuracy_log=log,
                                   accuracy_batch=values.get('effective_config', {}).get('batch_size'),
                                   accuracy_hardware=values.get('hardware'))
                if figure == 1 and model != 'SPEE':
                    published = references.get(('2', dataset, mode, '96', str(horizon), model), {})
                    row['paper_mse'] = number(published.get('mse'))
                yield row


def complete_aggregate(rows, field, op):
    values = [number(row.get(field)) for row in rows]
    return op(values) if None not in values else None


def chart_summary(figure, rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row['model']].append(row)
    summary = []
    for model, measures in groups.items():
        devices = {row['profile_hardware'] for row in measures if row.get('training_ms_per_iter') is not None}
        summary.append(dict(model=model,
                            paper_mse=complete_aggregate(measures, 'paper_mse', statistics.mean) if figure == 1 else None,
                            local_mse=complete_aggregate(measures, 'test_mse', statistics.mean),
                            training_ms_per_iter=complete_aggregate(measures, 'training_ms_per_iter', statistics.mean) if len(devices) == 1 else None,
                            peak_allocated_gb=complete_aggregate(measures, 'peak_allocated_gb', max) if len(devices) == 1 else None,
                            measured_profiles=sum(row.get('training_ms_per_iter') is not None for row in measures),
                            measured_accuracies=sum(row.get('test_mse') is not None for row in measures),
                            profile_hardware=';'.join(sorted(str(device) for device in devices)),
                            expected_horizons=len(measures)))
    return summary


def dot_panel(axis, summary, items, title):
    for field, label, color, marker, offset in items:
        points = [(i + offset, row[field]) for i, row in enumerate(summary) if row[field] is not None]
        if points:
            y, x = zip(*points)
            axis.scatter(x, y, label=label, color=color, marker=marker, s=35)
    axis.set_title(title, loc='left')
    if axis.collections and len(items) > 1:
        axis.legend(loc='best', fontsize=8)
    elif not axis.collections:
        axis.text(.04, .94, 'Awaiting measurements', transform=axis.transAxes, va='top', color='#55667b')
        axis.set_xticks([])
        axis.spines['bottom'].set_visible(False)


def profiles_and_accuracy(plt, figure, summary):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(11, 4.2), layout='constrained')
    for axis in axes:
        axis.set_yticks(range(len(summary)), labels=[row['model'] for row in summary])
        axis.grid(axis='y', alpha=.2)
    accuracy = [('local_mse', 'Local accuracy', '#197c69', 'o', .11 if figure == 1 else 0)]
    if figure == 1:
        accuracy.append(('paper_mse', 'Published Table 2 mean', '#78889c', 'D', -.11))
    dot_panel(axes[0], summary, accuracy, 'Test MSE')
    dot_panel(axes[1], summary, [('training_ms_per_iter', 'Measured', '#31678a', 'o', 0)], 'Training step (ms)')
    dot_panel(axes[2], summary, [('peak_allocated_gb', 'Measured', '#31678a', 'o', 0)], 'Peak allocated GPU (GB)')
    axes[0].set_ylim(len(summary) - .5, -.5)
    batch_note = ('Four-horizon accuracy mean at training batches. Timing and peak allocation use batch 4.' if figure == 1
                  else 'Weather M: accuracy and efficiency use batch 128 in separate runs.')
    return fig, batch_note


def curve_profiles(plt, figure, rows):
    fig, axes = plt.subplots(1, 2, sharey=figure == 7, figsize=(11, 4.2), layout='constrained')
    if figure == 7:
        for axis, model in zip(axes, CORE_MODELS, strict=True):
            for horizon in HORIZONS:
                series = [row.get('test_mse') for row in rows if row['model'] == model and row['horizon'] == horizon]
                if any(value is not None for value in series):
                    axis.plot(LOOKBACKS[7], [float('nan') if value is None else value for value in series],
                              marker='o', label=str(horizon))
            axis.set_title(model, loc='left')
        axes[0].set_ylabel('Test MSE')
        note = 'Weather M, four horizons. Lookback 96 reuses Table 4.'
    else:
        for axis, (field, label) in zip(axes, (('training_ms_per_iter', 'Training step (ms)'),
                                              ('peak_allocated_gb', 'Peak allocated GPU (GB)')), strict=True):
            for model in dict.fromkeys(row['model'] for row in rows):
                series = [row[field] for row in rows if row['model'] == model]
                if any(value is not None for value in series):
                    axis.plot(LOOKBACKS[8], [float('nan') if value is None else value for value in series],
                              marker='o', label=model)
            axis.set_xscale('log', base=2)
            axis.set_ylabel(label)
        note = 'Weather M, prediction horizon 96, batch 32.'
    for axis in axes:
        axis.set_xlabel('Input lookback (steps)')
        axis.set_xticks(LOOKBACKS[figure], labels=LOOKBACKS[figure])
        if axis.lines:
            axis.legend(loc='best', fontsize=8)
        else:
            axis.text(.04, .94, 'Awaiting measurements', transform=axis.transAxes, va='top', color='#55667b')
        axis.grid(axis='y', alpha=.2)
    return fig, note


def figure_coverage(figure, rows):
    measures = sum(row.get('training_ms_per_iter') is not None for row in rows)
    accuracies = sum(row.get('test_mse') is not None for row in rows)
    devices = sorted({str(row['profile_hardware']) for row in rows if row.get('training_ms_per_iter') is not None})
    versions = sorted({str(row['profile_torch_version']) for row in rows if row.get('training_ms_per_iter') is not None})
    report = dict(expected_rows=FIGURE_EXPECTED[figure], measured_accuracy=accuracies, measured_profiles=measures,
                  published_accuracy=sum(row.get('paper_mse') is not None for row in rows), profile_hardware=devices)
    if figure == 1:
        complete = measures == len(rows) and report['published_accuracy'] == 32 and accuracies == 12
    elif figure == 4:
        complete = measures == len(rows) and accuracies == len(rows)
    else:
        complete = (accuracies if figure == 7 else measures) == len(rows)
    comparable = figure == 7 or (len(devices) == len(versions) == 1 and 'None' not in devices + versions)
    report['status'] = 'complete' if complete and comparable and len(rows) == FIGURE_EXPECTED[figure] else 'partial'
    report['profile_torch_versions'] = versions
    return report


def render_figure(figure, rows, output, skip_plot):
    report = dict(observed_at=campaign.stamp(), **figure_coverage(figure, rows))
    raw = output / f'figure-{figure}-measurements.csv'
    dump_csv(raw, rows)
    report['measurements'] = raw.name
    if figure in (1, 4):
        summary = chart_summary(figure, rows)
        aggregates = output / f'figure-{figure}-aggregates.csv'
        dump_csv(aggregates, summary)
        report['aggregates'] = aggregates.name
    path = output / f'figure-{figure}.png'
    if skip_plot:
        report['plot'] = path.name if path.is_file() else None
        report['plot_refreshed'] = False
        return report
    if not any(report[key] for key in ('measured_profiles', 'measured_accuracy', 'published_accuracy')):
        path.unlink(missing_ok=True)
        report['plot'] = None
        return report
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    metadata = {'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 9, 'axes.titleweight': 'bold'}
    with plt.rc_context(metadata):
        fig, caption = profiles_and_accuracy(plt, figure, summary) if figure in (1, 4) else curve_profiles(plt, figure, rows)
        if figure in (7, 8) and report['status'] == 'partial':
            caption += ' Gaps indicate pending measurements.'
        if len(report['profile_hardware']) > 1 or len(report['profile_torch_versions']) > 1:
            caption += ' Profile environments differ across measurements.'
        fig.suptitle(f"Figure {figure} · {report['status'].capitalize()} evidence\n{caption}", x=.02, ha='left')
        fig.savefig(path, dpi=160)
        plt.close(fig)
        report['plot'] = path.name
        report['plot_refreshed'] = True
        report['plot_sha256'] = campaign.sha256(path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=TARGET)
    parser.add_argument('--figures', type=int, choices=(1, 4, 7, 8), nargs='*', default=(1, 4, 7, 8),
                        help='Select figures; pass without numbers to export tables alone')
    parser.add_argument('--skip-tables', action='store_true')
    parser.add_argument('--skip-plots', action='store_true', help='Export CSV and statuses without rendering PNGs')
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((campaign.PROJECT / 'reports').resolve()):
        parser.error('--output must be under 新方案/reports')
    manifest = campaign.load_manifest()
    settings = index_scenarios(manifest)
    only = None if not args.skip_tables else {row['scenario_id'] for row in settings.values() if (
        row['item'] in ('Figure 4', 'Figure 7') or
        row['dataset'] == 'electricity' and row['item'] == 'Table 2' or
        row['dataset'] == 'weather' and row['item'] == 'Table 4')}
    evidence = index_receipts(manifest, controlled=not args.skip_tables, wanted=only)
    references = campaign.read_table(AUDIT / 'published_scores.tsv', '\t')
    externals = load_external()
    output.mkdir(parents=True, exist_ok=True)
    if not args.skip_tables:
        rows = tables(settings, evidence, externals, references)
        dump_csv(output / 'tables-2-9.csv', rows)
        dump_csv(output / 'table-coverage.csv', list(table_coverage(rows)))
        dump_csv(output / 'controlled-full-series.csv', list(full_series_rows(manifest, evidence)))
    local = local_profiles(manifest, args.figures)
    ref_index = {tuple(row[key] for key in ('table', 'dataset', 'mode', 'lookback', 'horizon', 'model')): row
                 for row in references}
    ref_index = {(table, dataset.lower(), mode, lookback, horizon, model): row
                 for (table, dataset, mode, lookback, horizon, model), row in ref_index.items()}
    reports = {}
    for figure in dict.fromkeys(args.figures):
        observed = list(figure_rows(figure, settings, evidence, externals, local, ref_index))
        reports[str(figure)] = render_figure(figure, observed, output, args.skip_plots)
    if reports:
        status = output / 'figure-status.json'
        previous = json.loads(status.read_text(encoding='utf-8')) if status.is_file() else {}
        status.write_text(json.dumps(previous | reports, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'output': str(output), 'figures': reports}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
