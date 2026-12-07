from pathlib import Path
import json
import zipfile

work = Path('work')
transport = work/'traffic-peak-transport'
objective = work/'traffic-peak-objective'
out = Path('outputs')
trial = json.loads((transport/'results.json').read_text())
train = json.loads((objective/'results.json').read_text())
events = [json.loads(line) for line in (objective/'training.jsonl').read_text().splitlines()]
assert not trial['validation_gate_passed']
assert 'exploratory_test' not in trial
assert [r['updates'] for r in events if r['event']=='epoch'] == [755,1510,2265]
assert events[-1]['event']=='training_complete'
assert all('test' in r for r in train['comparisons'].values()) == train['validation_gate_passed']
result = dict(local_correction=trial,train_only_peak_objective=train,training_log=events)
result['validation_weight_interpolation'] = json.loads((objective/'rescue.json').read_text())
target = out/'traffic-peak-method-results.json'
target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
archive = out/'traffic-peak-method-evidence.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    z.write(target,target.name)
    z.write(transport/'decision.md','design/transport.md')
    z.write(objective/'decision.md','design/peak_objective.md')
    z.write(objective/'training.jsonl','logs/peak_objective-seed-2025.jsonl')
    for name in ('traffic_peak_transport.py','traffic_peak_objective.py','traffic_calendar_diagnostic.py','check_peak_weight_interpolation.py'):
        z.write(work/name,f'scripts/{name}')
with zipfile.ZipFile(archive) as z:
    assert len(z.infolist())==8 and z.testzip() is None
print(json.dumps(train,indent=2))
