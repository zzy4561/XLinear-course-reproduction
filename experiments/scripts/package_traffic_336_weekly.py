import hashlib
import json
import math
from pathlib import Path
import zipfile

work = Path('work')
run = work/'traffic-336-weekly-analog'
old = work/'traffic-336-seed-2028'
outputs = Path('outputs')
result = json.loads((run/'results.json').read_text())
assert result['horizon']==336 and result['seed']==2028
assert result['weekly_max_observed_relative_offset']<=0 and result['weekly_min_observed_relative_offset']==-167
assert result['test_windows']==3173 and result['validation_fit_windows']>0 and result['validation_holdout_windows']>0
original_report = json.loads((old/'results.json').read_text())
prior = original_report['comparisons']['fp32']['accuracy']['tiled256']['mse']
if 'test' in result['full']:
    assert math.isclose(result['full']['test']['xlinear']['overall']['mse'],prior,abs_tol=1e-7)
assert result['full']['checkpoint']['sha256']==hashlib.sha256((old/'seed-2028.pt').read_bytes()).hexdigest()
logs=[]
if (run/'narrow-train.jsonl').is_file():
    logs=[json.loads(line) for line in (run/'narrow-train.jsonl').read_text().splitlines()]
    assert [r['updates'] for r in logs if r['event']=='epoch']==[740,1480,2220]
    assert logs[-1]['event']=='training_complete'
    assert result['narrow']['checkpoint']['sha256']==hashlib.sha256((run/'narrow-seed-2028.pt').read_bytes()).hexdigest()
    result['narrow_train_log']=logs
result['relative_test_changes']={}
if 'test' in result['full']:
    anchor=result['full']['test']['xlinear']
    methods={'full_weekly':result['full']['test']['weekly']}
    if 'test' in result.get('narrow',{}):
        methods['narrow_weekly']=result['narrow']['test']['weekly']
    result['relative_test_changes']={
        key:{period:{metric:100*(current[period][metric]/anchor[period][metric]-1) for metric in anchor[period]}
             for period in anchor} for key,current in methods.items()
    }
reuse = run/'buffer-reuse.json'
if reuse.is_file():
    result['reuse_weekly_buffers'] = json.loads(reuse.read_text())
target=outputs/'traffic-336-weekly-analog-results.json'
target.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
archive=outputs/'traffic-336-weekly-analog-evidence.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    z.write(target,target.name)
    for name in ('decision.md','reproduce.md','narrow-train.jsonl'):
        if (run/name).is_file():
            z.write(run/name,name)
    z.write(old/'seed-2028.jsonl','prior-full-seed-2028.jsonl')
    for script in ('traffic_336_weekly_analog.py','traffic_seasonal_analogs.py','traffic_calendar_diagnostic.py',
                   'run_traffic_336_train.py','benchmark_analogs_graph.py','traffic_analogs_narrow.py','check_336_analog_reuse.py'):
        z.write(work/script,'scripts/'+script)
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None and z.read(target.name)==target.read_bytes()
print(json.dumps(dict(changes=result['relative_test_changes'],timing=result.get('narrow',{}).get('timing')),indent=2))
