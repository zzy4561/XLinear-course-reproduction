import json
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile


WORK = Path(__file__).resolve().parent
OUTPUT = WORK.parent / 'outputs'
PILOT = WORK / 'traffic-gate-pilot'
POOLED = WORK / 'traffic-gate-pooled'
SEEDS = (2025, 2026)
METHODS = dict(dense=PILOT, own=PILOT, random=PILOT, pearson=PILOT, innovation=PILOT,
               innovation_message=PILOT, pooled=POOLED, pooled_graph=POOLED)


def read_json(path):
    return json.loads(path.read_text(encoding='utf8'))


def main():
    diagnostics = read_json(PILOT / 'diagnostics.json')
    deployment = read_json(PILOT / 'deployment.json')
    assert diagnostics['dataset_sha256'] == 'cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16'
    assert diagnostics['splits'] == {'train': 12089, 'val': 1661, 'test': 3413}
    results = {
        'scope': dict(dataset='Traffic, 862 channels, 17,544 hourly rows', input_steps=96, output_steps=96,
                      all_sensors_predicted=True, training_d_model=128, official_profile_d_model=2048,
                      temporal_gate_width=64, seeds=SEEDS, epochs=8, batch_size=16,
                      splits='Official chronological 70/10/20; all complete target windows in validation/test',
                      selection='Groups and graph edges estimated from train only. Pooled variants are exploratory follow-ups.',
                      graph_loss='Training-only L1 discrepancy over one strongest positive innovation neighbor per sensor; weight 0.05.'),
        'data_profile': diagnostics,
        'lead_lag_proxy': read_json(PILOT / 'lagged-neighbor-probe.json'),
        'directed_ridge_probe': read_json(PILOT / 'directed-ridge.json'),
        'deployment': deployment,
        'trials': {},
    }
    for method, folder in METHODS.items():
        runs = []
        for seed in SEEDS:
            path = folder / f'{method}-{seed}.jsonl'
            rows = [json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
            assert [row['epoch'] for row in rows[:-1]] == list(range(1, 9))
            run = rows[-1]
            assert (run['method'], run['seed'], run['epochs'], run['updates']) == (method, seed, 8, 6040)
            assert run['best_epoch'] == min(rows[:-1], key=lambda row: row['val_mse'])['epoch']
            runs.append(run)
        results['trials'][method] = {'runs': runs, **{field: mean(r[field] for r in runs)
                                                   for field in ('val_mse', 'test_mse', 'test_mae', 'params')}}
    for method, trial in results['trials'].items():
        for metric in ('test_mse', 'test_mae'):
            baseline = results['trials']['dense']
            trial[f'{metric}_percent_vs_dense_by_seed'] = [100 * (r[metric] / b[metric] - 1)
                                                          for r, b in zip(trial['runs'], baseline['runs'])]
        print(method, trial['test_mse'], trial['test_mae'], trial['test_mse_percent_vs_dense_by_seed'])
    report = OUTPUT / 'traffic-variable-gate-results.json'
    report.write_text(json.dumps(results, indent=2) + '\n', encoding='utf8')
    with ZipFile(OUTPUT / 'traffic-variable-gate-reproduction.zip', 'w', compression=ZIP_DEFLATED) as archive:
        for filename in ('traffic_gate_pilot.py', 'traffic_gate_deployment.py', 'traffic_directed_ridge.py'):
            archive.write(WORK / filename, filename)
        for folder in (PILOT, POOLED):
            for log in sorted(folder.glob('*.jsonl')):
                archive.write(log, f'{folder.name}/{log.name}')
        archive.write(report, report.name)
        archive.writestr('usage.txt', 'Dependencies: Python, CUDA-enabled PyTorch, pandas, NumPy, SciPy.\n'
                         'Use the XLinear course checkout at commit 4a8c5cb and the Traffic CSV named in the results.\n'
                         'Set --repo and --data to their local paths. The data CSV and repository are separate.\n\n'
                         'python traffic_gate_pilot.py --repo REPO --data traffic.csv --output pilot\n'
                         'python traffic_gate_pilot.py --repo REPO --data traffic.csv --output followup --methods pooled pooled_graph\n'
                         'python traffic_gate_deployment.py --repo REPO --data traffic.csv --output deployment.json\n'
                         'python traffic_directed_ridge.py --data traffic.csv --output residual-ridge.json\n')


if __name__ == '__main__':
    main()
