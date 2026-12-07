import hashlib
import json
from pathlib import Path

import pandas as pd
import torch

from traffic_calendar_diagnostic import DATA, WORK, L, H, base, load_inputs, templates, windows
from traffic_seasonal_analogs import RUN, Analogs, apply, evaluate, fit, model_for, pass_gate
import run_traffic_calendar_train as trainer


def load_narrow(seed):
    if seed == 2025:
        return model_for(seed,narrow=True)
    filename = RUN/'narrow-training'/f'seed-{seed}'/'narrow'/'checkpoint.pt'
    width = base.WIDTH
    try:
        base.WIDTH = 1024
        model = base.make_model(seed).eval()
    finally:
        base.WIDTH = width
    data = torch.load(filename,weights_only=True,map_location='cpu')
    assert data['seed']==seed
    model.load_state_dict(data['model'])
    return model,hashlib.sha256(filename.read_bytes()).hexdigest()


def benchmark(old, compact, compact_tiled, val, issues, hold, analog, coeff):
    results = {}
    for n in (1,16):
        if n == 1:
            old_ready = base.FoldedXLinear(old)
            narrow_ready = base.FoldedXLinear(compact)
        else:
            old_ready = base.TiledFoldedXLinear(old,256)
            narrow_ready = compact_tiled
        clock = issues[hold::23][:n].contiguous()
        sample = val[hold::23][:n,:L].contiguous()
        def with_week(x):
            return apply(narrow_ready(x),analog.prepare(clock,'weekly'),coeff)
        results[str(n)] = base.benchmark(dict(xlinear_full=old_ready, xlinear_narrow=narrow_ready,
                                                weekly_narrow=with_week),sample,41)
    return results


def main():
    torch.backends.cuda.matmul.allow_tf32=False
    full_report = json.loads((RUN/'results.json').read_text())
    assert len(full_report['trials'])==3 and full_report['narrow_width_probe']['gate_against_full']
    values, phases, bounds = load_inputs()
    datestamps=pd.to_datetime(pd.read_csv(DATA,usecols=['date'])['date']).to_numpy()
    hours=torch.as_tensor(datestamps.astype('datetime64[h]').astype('int64'),device='cuda')
    assert torch.equal((hours+72).remainder(168),phases)
    train_end = bounds['train'][1]
    analog = Analogs(values,phases,hours,templates(values,phases,train_end)['week_median'])
    cutoff = torch.quantile(values[:train_end],.95,dim=0)
    parts = windows(values,bounds)
    issue = {name:torch.arange(lo+L-1,hi-H,device='cuda') for name,(lo,hi) in bounds.items()}
    cut = full_report['validation_fit_windows']
    hold = cut+H-1
    old, sha = model_for(2025)
    assert sha==full_report['trials'][0]['checkpoint_hash']
    compact, sha = load_narrow(2025)
    known = full_report['narrow_width_probe']
    assert sha==known['checkpoint_hash']
    coefficient = torch.as_tensor(known['coefficients']['weekly'],device='cuda',dtype=torch.float32)
    known['timing'] = benchmark(old,compact,base.TiledFoldedXLinear(compact,256),parts['val'],
                                issue['val'],hold,analog,coefficient)
    print('NARROW TIMING',json.dumps(known['timing']),flush=True)
    gate = known['timing']['16']['weekly_narrow']['median_ms'] <= .8*known['timing']['16']['xlinear_full']['median_ms']
    cases=[known]
    del old,compact
    if gate:
        trainer.RUN = RUN/'narrow-training'
        trainer.RUN.mkdir(exist_ok=True)
        base.WIDTH = 1024
        dataset = {k:(v[:,:L],v[:,L:]) for k,v in parts.items() if k!='test'}
        for seed in (2026,2027):
            trainer.train_variant('narrow',dataset,seed)
        base.WIDTH = 2048
        torch.backends.cuda.matmul.allow_tf32=False
        for t in full_report['trials'][1:]:
            seed=t['seed']
            compact,sha=load_narrow(seed)
            tiled=base.TiledFoldedXLinear(compact,256)
            ws=fit(tiled,parts['val'][:cut],issue['val'][:cut],analog)
            val=evaluate(tiled,parts['val'][hold:],issue['val'][hold:],analog,ws,cutoff)
            passes=pass_gate({'xlinear':t['validation']['xlinear'],'daily':val['daily'],'weekly':val['weekly']})
            report=dict(seed=seed,width=1024,checkpoint_hash=sha,
                        validation=val,gate_against_full=passes,coefficients={k:w.tolist() for k,w in ws.items()})
            if passes:
                report['test']=evaluate(tiled,parts['test'],issue['test'],analog,ws,cutoff)
            full,_=model_for(seed)
            report['timing']=benchmark(full,compact,tiled,parts['val'],issue['val'],hold,analog,ws['weekly'])
            cases.append(report)
            print('NARROW',seed,json.dumps(report['test']['weekly'] if passes else report['validation']),flush=True)
            del full,compact,tiled
    result=dict(throughput_gate=gate,trials=cases,precision='FP32 TF32 off',repetitions=41)
    (RUN/'narrow-extension.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')


if __name__ == '__main__':
    main()
