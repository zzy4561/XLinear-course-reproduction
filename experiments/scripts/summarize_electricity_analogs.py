import json
import math
import statistics
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

WORK = Path(__file__).resolve().parent
RUN = WORK / 'electricity-analog'
OUT = WORK.parent / 'outputs'
SEEDS = (2025, 2026, 2027)
DATA_URL = ('https://huggingface.co/datasets/thuml/Time-Series-Library/blob/'
            'ffdb671c1a34bbed9fa689dbc4bcbf1ac7c5ba4a/electricity/electricity.csv')
NAMES = ('mse', 'mae', 'mse_by_day', 'mae_by_day')
PAIRS = (('contextual_96', 'xlinear_96'), ('contextual_96', 'blend_96'),
         ('contextual_96', 'xlinear_192'), ('contextual_96', 'recent_calendar_96'),
         ('contextual_192', 'xlinear_192'), ('contextual_192', 'recent_calendar_192'),
         ('contextual_192', 'blend_192'), ('contextual_192', 'contextual_96'))


def average(trials, part):
    out = {}
    for method in trials[0][part]:
        runs = [trial[part][method] for trial in trials]
        out[method] = {name: statistics.mean(run[name] for run in runs) for name in NAMES[:2]}
        for name in NAMES[2:]:
            out[method][name] = [statistics.mean(values) for values in zip(*(run[name] for run in runs))]
    return out


def comparisons(trials, means):
    results = []
    for method, baseline in PAIRS:
        by_seed = {}
        for trial in trials:
            metrics = trial['test']
            by_seed[trial['seed']] = {name: 100 * (1 - metrics[method][name] / metrics[baseline][name])
                                     for name in NAMES[:2]}
        mean_relative = {name: 100 * (1 - means[method][name] / means[baseline][name]) for name in NAMES[:2]}
        wins = {name: sum(scores[name] > 0 for scores in by_seed.values()) for name in NAMES[:2]}
        results.append(dict(method=method, baseline=baseline, test_percent_error_reduction=mean_relative,
                            test_percent_error_reduction_by_seed=by_seed, test_seeds_improved=wins))
    return results


def main():
    trials = [json.loads((RUN / f'seed-{seed}-results.json').read_text(encoding='utf-8')) for seed in SEEDS]
    first = json.loads((RUN / 'pilot-initial-results.json').read_text(encoding='utf-8'))
    for part in ('test', 'validation'):
        assert {name: trials[0][part][name] for name in first[part]} == first[part]
    assert trials[0]['expansion_gate_passed'] and [t['seed'] for t in trials] == list(SEEDS)
    for trial in trials:
        assert trial['windows'] == {'train': 18125, 'val': 2537, 'test': 5165}
        assert trial['calibration_fit_windows'] + trial['calibration_embargo_windows'] + trial['calibration_validation_windows'] == 2537
        assert trial['channels'] == 321 and trial['prediction_steps'] == 96
        for part in ('validation', 'test'):
            for scores in trial[part].values():
                for metric in NAMES[:2]:
                    assert math.isclose(scores[metric], statistics.mean(scores[f'{metric}_by_day']))
        assert all(len(batch) == 16 for batch in trial['timing'].values())
    tests = average(trials, 'test')
    timing = {batch: {path: statistics.median(t['timing'][batch][path]['median_ms'] for t in trials)
                      for path in timings} for batch, timings in trials[0]['timing'].items()}
    summary = dict(dataset_url=DATA_URL, trials=trials, test_mean_across_seeds=tests,
                   test_pairwise_comparisons=comparisons(trials, tests),
                   elapsed_ms_median_across_seeds=timing, validation_mean_across_seeds=average(trials, 'validation'))
    result_path = OUT / 'electricity-weekly-analogs-results.json'
    result_path.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
    scripts = ('train_electricity_analogs.py', 'eval_electricity_analogs.py', 'traffic_calendar_diagnostic.py',
               'traffic_seasonal_analogs.py', 'benchmark_analogs_graph.py', 'traffic_analogs_narrow.py',
               'run_traffic_calendar_train.py')
    archive = OUT / 'electricity-weekly-analogs-evidence.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED) as bundle:
        bundle.write(result_path, result_path.name)
        bundle.write(RUN / 'decision.md', 'design/decision.md')
        bundle.write(RUN / 'reproduce.md', 'reproduce.md')
        bundle.write(RUN / 'pilot-initial-results.json', 'design/pilot-initial-results.json')
        for script in scripts:
            bundle.write(WORK / script, f'scripts/{script}')
        for helper in ('traffic_inference.py', 'fold_xlinear_inference.py'):
            bundle.write(WORK / 'XLinear-course-reproduction' / 'project' / helper, f'project-helpers/{helper}')
        for seed in SEEDS:
            for history in (96, 192):
                name = f'seed-{seed}-lookback-{history}.jsonl'
                bundle.write(RUN / name, f'logs/{name}')
    with ZipFile(archive) as bundle:
        assert bundle.testzip() is None and bundle.read(result_path.name) == result_path.read_bytes()
    print(json.dumps({key: summary[key] for key in ('test_mean_across_seeds', 'test_pairwise_comparisons',
                                                    'elapsed_ms_median_across_seeds')}, indent=2))


if __name__ == '__main__':
    main()
