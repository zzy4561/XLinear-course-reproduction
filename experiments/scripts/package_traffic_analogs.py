from pathlib import Path
import json
import statistics
import zipfile

work = Path('work')
run = work/'traffic-seasonal-analogs'
out = Path('outputs')
full = json.loads((run/'results.json').read_text())
compact = json.loads((run/'narrow-extension.json').read_text())
assert full['forecast_horizon']==96 and full['history_available_hours']==192
assert len(full['trials'])==3 and all(t['gate_passed'] for t in full['trials'])
assert len(compact['trials'])==3 and all(t['gate_against_full'] for t in compact['trials'])
assert [r['seed'] for r in full['trials']] == [2025,2026,2027]
assert [r['seed'] for r in compact['trials']] == [2025,2026,2027]
keys = ('mse','mae','high_mse','ordinary_mse')
def stats(values):
    return {'mean':statistics.mean(values),'sample_sd':statistics.stdev(values)}
def summarize(rows):
    return {m:stats([v[m] for v in rows]) for m in keys}
summary = {key:summarize([r['test'][key] for r in full['trials']])
           for key in ('xlinear','common','daily','weekly')}
summary['weekly_1024'] = summarize([r['test']['weekly'] for r in compact['trials']])
summary['xlinear_1024'] = summarize([r['test']['xlinear'] for r in compact['trials']])
pairs = [dict(seed=f['seed'],baseline=f['test']['xlinear'],narrow=c['test']['weekly'])
         for f,c in zip(full['trials'],compact['trials'])]
timing = {n:{name:{metric:stats([t['timing'][n][name][metric] for t in compact['trials']])
                   for metric in ('median_ms','peak_extra_mib')}
             for name in ('xlinear_full','xlinear_narrow','weekly_narrow')} for n in ('1','16')}
out_data = dict(full_width=full,narrow_trial=compact,test_summary=summary,timing_summary=timing,
                paired_full_vs_weekly_narrow=pairs,
                test_percent_changes_weekly_1024_vs_prior_full={m:100*(summary['weekly_1024'][m]['mean']/summary['xlinear'][m]['mean']-1)
                                                             for m in keys})
extra = run/'cuda-graph-timing.json'
if extra.is_file():
    out_data['graph_inference_timing'] = json.loads(extra.read_text())
controls = run/'same_week_controls.json'
if controls.is_file():
    out_data['same_week_controls'] = json.loads(controls.read_text())
narrow_controls = run/'narrow_week_controls.json'
if narrow_controls.is_file():
    out_data['narrow_week_ablation'] = json.loads(narrow_controls.read_text())
output = out/'traffic-weekly-analogs-results.json'
output.write_text(json.dumps(out_data,indent=2,allow_nan=False),encoding='utf-8')
archive = out/'traffic-weekly-analogs-evidence.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
    z.write(output,output.name)
    z.write(run/'reproduce.md','reproduce.md')
    for name in ('decision.md','narrow-extension.md'):
        z.write(run/name,'design/'+name)
    for file in ('traffic_seasonal_analogs.py','traffic_analogs_narrow.py','traffic_calendar_diagnostic.py',
                 'run_traffic_calendar_train.py','benchmark_analogs_graph.py','check_weekly_analog_controls.py','check_narrow_analog_controls.py'):
        if (work/file).is_file():
            z.write(work/file,'scripts/'+file)
    z.write(work/'traffic-calendar'/'seed-2025'/'narrow'/'train.jsonl','logs/seed-2025-narrow.jsonl')
    for seed in (2026,2027):
        f=run/'narrow-training'/f'seed-{seed}'/'narrow'/'train.jsonl'
        epochs=[json.loads(line)['epoch'] for line in f.read_text().splitlines() if json.loads(line)['event']=='epoch']
        assert epochs == [1,2,3]
        z.write(f,f'logs/seed-{seed}-narrow.jsonl')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
print(json.dumps(dict(summary=summary,timing=timing,changes=out_data['test_percent_changes_weekly_1024_vs_prior_full']),indent=2))
