import hashlib
import json
import math
import zipfile
from pathlib import Path

work = Path('work')
run = work / 'traffic-calendar'
out = Path('outputs')
seeds = [2025, 2026, 2027]
test_path = run / 'evaluation-test-2025-2026-2027.json'
val_path = run / 'evaluation-val-2025.json'
test = json.loads(test_path.read_text(encoding='utf-8'))
val = json.loads(val_path.read_text(encoding='utf-8'))
previous = json.loads((out/'traffic-main-innovation-results.json').read_text(encoding='utf-8'))
protocol = json.loads((run/'candidate-protocol.json').read_text(encoding='utf-8'))
assert test['seeds'] == seeds and test['windows'] == previous['protocol']['input_windows']['test']
pairs = []
for trial in test['trials']:
    seed = trial['seed']
    scores = trial['accuracy']
    for metric in ('mse','mae'):
        assert math.isclose(scores['full'][metric], scores['author_implementation'][metric], abs_tol=1e-7)
    for kind in ('calendar', 'full'):
        ckpt = (run / f'seed-{seed}' / kind / 'checkpoint.pt') if kind == 'calendar' else work / 'traffic-main-innovation' / f'seed-{seed}.pt'
        assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == trial['weights'][kind]['sha256']
    pairs.append(dict(seed=seed, **{key: scores['calendar'][key]-scores['full'][key] for key in ('mse','mae')}))

avg = test['summary']
error_changes = {metric: 100*(avg['calendar'][metric]['mean']/avg['full'][metric]['mean']-1)
                 for metric in ('mse','mae')}
timing_changes = {b: {metric: 100*(avg['calendar']['timing'][b][metric]['mean']/avg['full']['timing'][b][metric]['mean']-1)
                      for metric in ('median_ms','peak_extra_mib')} for b in ('1','16')}
payload = dict(protocol=protocol, calendar_diagnostic=json.loads((run/'diagnostic.json').read_text()),
               pilot_validation=val, final_test=test, paired_accuracy_deltas=pairs,
               test_percent_delta_vs_equivalent_full=error_changes,
               runtime_percent_delta_vs_equivalent_full=timing_changes)
for filename, key in [('error-breakdown.json', 'seed_2025_error_breakdown'), ('peak-calibration.json', 'exploratory_peak_calibration')]:
    if (run/filename).is_file():
        payload[key] = json.loads((run/filename).read_text(encoding='utf-8'))
deliverable = out/'traffic-calendar-residual-results.json'
deliverable.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')

archive = out/'traffic-calendar-residual-evidence.zip'
source_names = ('traffic_calendar_diagnostic.py', 'run_traffic_calendar_train.py', 'run_traffic_calendar_eval.py', 'traffic_calendar_error_breakdown.py', 'traffic_calendar_peak_calibration.py')
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for name in source_names:
        z.write(work / name, f'scripts/{name}')
    for name in ('reproduce.md', 'decision.md', 'candidate-protocol.json'):
        z.write(run / name, name)
    for log in run.glob('seed-*/*/train.jsonl'):
        z.write(log, 'logs/' + str(log.relative_to(run)).replace('\\', '/'))
    for seed in seeds:
        z.write(work/'traffic-main-innovation'/f'seed-{seed}.jsonl', f'logs/old-full/seed-{seed}.jsonl')
    z.write(deliverable, deliverable.name)
with zipfile.ZipFile(archive) as z:
    assert len([x for x in z.namelist() if '/train.jsonl' in x]) == 4
    assert z.testzip() is None
print(json.dumps(dict(comparison=avg, pairs=pairs, error_changes=error_changes, timing_changes=timing_changes),indent=2))
