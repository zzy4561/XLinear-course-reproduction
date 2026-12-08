"""Check the full experiment scope against actual training and figure receipts."""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
import subprocess
import sys

import campaign
import assess_spee
import plot_paper_tables as paper
import profile_spee


PROJECT = campaign.PROJECT
REPORTS = PROJECT / 'reports'


def read_json(path):
    try:
        value = json.loads(path.read_text(encoding='utf-8-sig'))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def external_checks():
    coverage = read_json(REPORTS / 'external-audit' / 'externals-coverage.json')
    checks = {}
    for section, expected in (
        ('tests', {'table2': 28, 'table3': 60, 'table5': 32}),
        ('profiles', {'figure1': 28, 'figure4': 8, 'figure8': 35}),
        ('figure_accuracy', {'figure4-accuracy': 8}),
        ('examples', {'figure3': 5, 'figure5': 2}),
    ):
        for group, required in expected.items():
            found = coverage.get(section, {}).get(group, {})
            checks[group] = dict(required=required, validated=found.get('completed', 0),
                                 pending=found.get('pending', required), failed=found.get('failed', 0))
    return checks


def example_checks():
    evidence = read_json(REPORTS / 'paper-examples' / 'paper-example-status.json')
    architecture = REPORTS / 'paper-examples' / 'figure2-model-wiring.png'
    results = {'2': dict(complete=valid_png(architecture), figure=architecture.name)}
    for figure in ('3', '5', '6'):
        item = evidence.get(figure, {})
        path = REPORTS / 'paper-examples' / item['figure'] if item.get('figure') else None
        results[figure] = dict(complete=bool(path and valid_png(path) and item.get('status') == 'complete'
                                            and not item.get('missing', ['unknown'])),
                               **{key: item[key] for key in ('status', 'missing', 'rejected') if key in item})
    return results


def csv_matches(path, expected):
    columns = list(dict.fromkeys(key for row in expected for key in row))
    try:
        with path.open(encoding='utf-8-sig', newline='') as source:
            reader = csv.DictReader(source)
            actual = list(reader)
            return reader.fieldnames == columns and actual == [
                {key: str(row[key]) if row.get(key) is not None else '' for key in columns}
                for row in expected
            ]
    except (OSError, UnicodeError, csv.Error):
        return False


def valid_png(path):
    try:
        with path.open('rb') as source:
            if source.read(8) != b'\x89PNG\r\n\x1a\n':
                return False
            source.seek(-12, 2)
            return source.read(12) == b'\0\0\0\0IEND\xaeB`\x82'
    except OSError:
        return False


def table_counts(rows, table):
    selected = [row for row in rows if row['table'] == table]
    metrics = paper.METRICS if table == '3' else paper.METRICS[:2]
    counts = {'rows': len(selected)}
    for label, allowed in (('official_original', campaign.FINISHED), ('official_spee', campaign.FINISHED),
                           ('external_comparator', {'measured-reconstruction'})):
        counts[label] = sum(row.get(f'{label}_status') in allowed and bool(row.get(f'{label}_log')) and
                            all(paper.number(row.get(f'{label}_{metric}')) is not None for metric in metrics)
                            for row in selected)
    seeds = ','.join(map(str, campaign.SEEDS))
    counts['controlled'] = sum(row.get('controlled_status') == 'complete' and row.get('controlled_paired_seeds') == seeds
                               and all(row.get(f'controlled_{method}_logs') for method in ('original', 'spee'))
                               and all(paper.number(row.get(f'controlled_{method}_{metric}_{stat}')) is not None
                                       for method in ('original', 'spee', 'delta') for metric in metrics
                                       for stat in ('mean', 'sd')) for row in selected)
    return counts


def tables_and_figures(manifest, cases):
    directory = REPORTS / 'paper-tables'
    settings = paper.index_scenarios(manifest)
    receipts = paper.index_case_statuses(cases)
    inventory = paper.load_external()
    refs = campaign.read_table(paper.AUDIT / 'published_scores.tsv', '\t')
    rows = paper.tables(settings, receipts, inventory, refs)
    matches = (csv_matches(directory / 'tables-2-9.csv', rows)
               and csv_matches(directory / 'table-coverage.csv', list(paper.table_coverage(rows))))
    required_fields = ('rows', 'official_original', 'official_spee', 'controlled', 'external_comparator')
    tables = {}
    for table, expected in paper.TABLE_EXPECTED.items():
        observed = table_counts(rows, table)
        required = dict(zip(required_fields, expected, strict=True))
        tables[table] = dict(complete=observed == required and matches, required=required, verified=observed)

    figure_index = {(row['table'], row['dataset'].lower(), row['mode'], row['lookback'], row['horizon'], row['model']): row
                    for row in refs}
    local_profiles = paper.local_profiles(manifest, paper.FIGURE_EXPECTED)
    reported = read_json(directory / 'figure-status.json')
    figures = {}
    for figure in paper.FIGURE_EXPECTED:
        measurements = list(paper.figure_rows(figure, settings, receipts, inventory, local_profiles, figure_index))
        evidence = paper.figure_coverage(figure, measurements)
        status = reported.get(str(figure), {})
        plot = directory / f'figure-{figure}.png'
        current_csv = csv_matches(directory / f'figure-{figure}-measurements.csv', measurements)
        if figure in (1, 4):
            current_csv = current_csv and csv_matches(directory / f'figure-{figure}-aggregates.csv',
                                                      paper.chart_summary(figure, measurements))
        current_plot = (status.get('plot') == plot.name and status.get('plot_refreshed') is True
                        and valid_png(plot) and status.get('plot_sha256') == campaign.sha256(plot))
        current_status = all(status.get(key) == value for key, value in evidence.items())
        figures[str(figure)] = dict(**evidence, current_csv=current_csv, current_plot=current_plot,
                                    current_status=current_status,
                                    complete=evidence['status'] == 'complete' and current_csv
                                             and current_plot and current_status)
    return dict(tables=tables, tables_match_current_evidence=matches, figures=figures)


def full_series_checks(manifest, cases):
    eligible = {row['scenario_id'] for row in manifest['scenarios'].values() if row['spee_applicable']}
    expected = {(scenario, seed, method) for scenario in eligible for seed in campaign.SEEDS
                for method in ('original', 'spee')}
    verified = {(case['scenario_id'], case['seed'], case['method']) for case in cases
                if case['protocol'] == 'controlled' and case['state'] in campaign.FINISHED}
    complete_pairs = sum(all((scenario, seed, method) in verified for method in ('original', 'spee'))
                         for scenario in eligible for seed in campaign.SEEDS)
    receipts = paper.index_case_statuses(cases)
    series = list(paper.full_series_rows(manifest, receipts))
    current_csv = csv_matches(REPORTS / 'paper-tables/controlled-full-series.csv', series)
    exported = sum(row.get('controlled_status') == 'complete' and all(
        paper.number(row.get(f'controlled_{method}_{metric}_{stat}')) is not None
        for method in ('original', 'spee', 'delta') for metric in paper.METRICS[:2]
        for stat in ('mean', 'sd')) for row in series)
    return dict(complete=len(eligible) == exported == 195 and expected <= verified and current_csv,
                scenarios=len(eligible), required_scenarios=195, exported_complete_scenarios=exported,
                current_csv=current_csv, required_seed_pairs=len(expected) // 2, verified_seed_pairs=complete_pairs,
                verified_runs=len(verified & expected))


def input_integrity(manifest):
    paths = defaultdict(set)
    for setup in manifest['scenarios'].values():
        paths[campaign.WORKSPACE / setup['data_path']].add(setup['data_sha256'])
        recipe = (campaign.WORKSPACE / setup['recipe'] if setup['recipe']
                  else campaign.REPO / setup['author_script'])
        paths[recipe].add(setup['recipe_sha256'])
    problems = []
    for path, expected in sorted(paths.items()):
        relative = path.relative_to(campaign.WORKSPACE).as_posix()
        if len(expected) != 1:
            problems.append(dict(path=relative, expected=sorted(expected), reason='conflicting frozen fingerprints'))
            continue
        try:
            digest = campaign.sha256(path)
        except OSError as error:
            problems.append(dict(path=relative, reason=str(error)))
            continue
        if digest not in expected:
            problems.append(dict(path=relative, expected=next(iter(expected)), observed=digest,
                                 reason='current input differs from the frozen fingerprint'))
    return dict(complete=bool(paths) and not problems, required=len(paths), validated=len(paths) - len(problems),
                problems=problems)


def check():
    manifest = campaign.load_manifest()
    cases = [dict(case, **campaign.case_status(case)) for case in manifest['cases']]
    open_launches = campaign.open_attempts()
    training = defaultdict(Counter)
    for row in cases:
        if row['state'] not in campaign.FINISHED and row['case_id'] in open_launches:
            row['state'] = 'awaiting-terminal-log'
            row['reason'] = 'The recorded launch has no verified final result yet.'
        training[row['phase']][row['state']] += 1
    missing = [dict(case=row['case_id'], state=row['state'], reason=row.get('reason'))
               for row in cases if row['state'] not in campaign.FINISHED]
    disagreements = campaign.pair_discrepancies(cases)
    original_and_spee_profiles = []
    for row in manifest['hooks']['xlinear_profiles']:
        setup = profile_spee.setup_for(row, manifest)
        expected = dict(row, data_sha256=setup['data_sha256'], recipe_sha256=setup['recipe_sha256'],
                        model_sha256=campaign.current_model_digest(), performance_scope=profile_spee.SCOPE)
        if profile_spee.valid_receipt(profile_spee.receipt_path(row), expected):
            original_and_spee_profiles.append(row)
    external = external_checks()
    examples = example_checks()
    paper_report = tables_and_figures(manifest, cases)
    series = full_series_checks(manifest, cases)
    integrity = input_integrity(manifest)
    inference_path = PROJECT / 'results/profiles/do425012-inference.json'
    assessment = assess_spee.assess(inference_path)
    inference = assessment['inference']
    mechanism = assessment['synthetic']
    native_log = PROJECT / 'results/native-author/etth1-ms-96-96-2025.log'
    other_artifacts = {
        'native_author': native_log.is_file() and any(line.lstrip().lower().startswith('mse:')
                                                     for line in native_log.read_text(encoding='utf-8').splitlines()),
        'paired_inference': inference['state'] in ('passed', 'failed'),
        'mechanism': mechanism['state'] == 'available' and mechanism.get('seeds') == list(campaign.SEEDS),
        'tables_2_to_9': all(table['complete'] for table in paper_report['tables'].values()),
    }
    complete = (not missing and not disagreements and integrity['complete']
                and series['complete'] and all(figure['complete'] for figure in paper_report['figures'].values())
                and len(original_and_spee_profiles) == len(manifest['hooks']['xlinear_profiles'])
                and all(row['validated'] == row['required'] for row in external.values())
                and all(row['complete'] for row in examples.values()) and all(other_artifacts.values()))
    return dict(complete=complete, updated=datetime.now().astimezone().isoformat(timespec='seconds'),
                training=dict(training), open_launches=open_launches,
                paired_protocol_issues=disagreements, missing_training=missing,
                profiles=dict(required=len(manifest['hooks']['xlinear_profiles']),
                              validated=len(original_and_spee_profiles)),
                external=external, prediction_figures=examples, full_series=series, paper_tables_and_figures=paper_report,
                input_integrity=integrity,
                paired_inference=inference, other_artifacts=other_artifacts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait-pid', type=int)
    parser.add_argument('--refresh', action='store_true')
    parser.add_argument('--require-complete', action='store_true')
    args = parser.parse_args()
    if args.wait_pid is not None:
        if args.wait_pid < 1:
            parser.error('--wait-pid must be positive.')
        subprocess.run(['pwsh', '-NoProfile', '-NonInteractive', '-Command',
                        f'Wait-Process -Id {args.wait_pid} -ErrorAction SilentlyContinue'], check=False)
    refresh_errors = []
    if args.refresh:
        for entry, *options in (
            ('external/run_comparators.py', 'audit', '--output', 'reports/external-audit'),
            ('plot_spee.py', '--logs', 'results', '--output', 'reports/spee'),
            ('plot_paper_tables.py',),
            ('plot_paper_examples.py', '--output', 'reports/paper-examples'),
            ('plot_model_wiring.py',),
            ('assess_spee.py',),
        ):
            completed = subprocess.run([sys.executable, '-B', '-X', 'utf8',
                                        str(campaign.RUNNER / entry), *options], cwd=PROJECT, check=False)
            if completed.returncode:
                refresh_errors.append(entry)
    result = check()
    if refresh_errors:
        result.update(complete=False, refresh_errors=refresh_errors)
    REPORTS.mkdir(parents=True, exist_ok=True)
    output = REPORTS / 'delivery-status.json'
    temporary = output.with_suffix('.json.partial')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(output)
    print(json.dumps({k: v for k, v in result.items() if k != 'missing_training'}, ensure_ascii=False, indent=2))
    if args.require_complete and not result['complete']:
        raise SystemExit('Full experiment evidence is not complete.')


if __name__ == '__main__':
    main()
