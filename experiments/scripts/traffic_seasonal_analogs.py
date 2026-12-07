import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from traffic_calendar_diagnostic import DATA, WORK, L, H, base, load_inputs, templates, windows

RUN = WORK / 'traffic-seasonal-analogs'
DAY = 24
DAYS = H // DAY
K = 6
RIDGE = .002
SEEDS = (2025,2026,2027)
VARIANTS = {'common':4,'daily':K,'weekly':K}


class Analogs:
    def __init__(self, series, phase, hour_ids, period_table):
        self.series = series
        self.phase = phase
        self.hours = hour_ids
        self.table = period_table
        self.residual = series - period_table[phase]
        self.forecast_offsets = torch.arange(1,H+1,device=series.device)
        self.recent_offsets = torch.arange(-23,1,device=series.device)

    def known(self, expected_hour, issue):
        candidate = torch.searchsorted(self.hours, expected_hour.contiguous()).clamp(0,len(self.hours)-1)
        valid = (self.hours[candidate] == expected_hour) & (candidate <= issue[:,None])
        return candidate, valid

    @torch.inference_mode()
    def prepare(self, issue, mode):
        ahead = self.hours[issue,None] + self.forecast_offsets
        # 1970-01-01 was a Thursday. Phase starts on Mondays.
        phase = (ahead + 3*DAY).remainder(168)
        typical = self.table[phase]
        recent, available = self.known(self.hours[issue,None] + self.recent_offsets,issue)
        current = self.residual[recent]
        current = current.masked_fill(~available[...,None], 0)
        mean = current.sum(dim=1) / available.sum(dim=1,keepdim=True).clamp_min(1)
        recent_short = current[:,-4:].sum(dim=1) / available[:,-4:].sum(dim=1,keepdim=True).clamp_min(1)
        common = (typical, mean[:,None,:], (recent_short-mean)[:,None,:])
        if mode == 'common':
            return common
        period = 168 if mode == 'weekly' else DAY
        analog_time = ahead - 168 if mode == 'weekly' else (
            ahead - self.forecast_offsets.add(DAY-1).div(DAY,rounding_mode='floor')*DAY
        )
        analog_indices, analog_valid = self.known(analog_time,issue)
        analog = (self.series[analog_indices]-typical).masked_fill(~analog_valid[...,None], 0)
        observed_counterpart, legal = self.known(self.hours[issue,None] + self.recent_offsets - period,issue)
        counterpart = self.residual[observed_counterpart]
        pair_valid = legal & available
        x = current.masked_fill(~pair_valid[...,None],0).clamp(-4,4)
        y = counterpart.masked_fill(~pair_valid[...,None],0).clamp(-4,4)
        agreement = ((x*y).sum(dim=1) / (x.square().sum(dim=1)*y.square().sum(dim=1)+1e-5).sqrt()).clamp(0,1)
        agreement = agreement.masked_fill(pair_valid.sum(dim=1,keepdim=True)<12,0)
        return (*common,analog,analog*agreement[:,None,:])


def design(pred, signals):
    typical, mean, slope, *analog = signals
    return torch.stack([torch.ones_like(pred),typical-pred,mean.expand_as(pred),slope.expand_as(pred),*analog],dim=-1)


def forecast_batched(model, w):
    return (model(a.contiguous()) for a in w.split(base.BATCH))


@torch.inference_mode()
def fit(model, frames, issue, analog):
    sums = {name:(torch.zeros(DAYS,k,k,device='cuda',dtype=torch.float64),
                  torch.zeros(DAYS,k,1,device='cuda',dtype=torch.float64))
            for name,k in VARIANTS.items()}
    for x,i,p in zip(frames.split(base.BATCH),issue.split(base.BATCH),forecast_batched(model,frames[:,:L])):
        y = x[:,L:] - p
        by_day_y = y.reshape(len(x),DAYS,DAY,-1).transpose(0,1).reshape(DAYS,-1,1)
        for mode,k in VARIANTS.items():
            a = design(p,analog.prepare(i,mode)).reshape(len(x),DAYS,DAY,-1,k)
            a = a.transpose(0,1).reshape(DAYS,-1,k)
            xx,xy = sums[mode]
            xx.add_(a.mT @ a)
            xy.add_(a.mT @ by_day_y)
    count = len(frames) * DAY * frames.shape[-1]
    return {name:torch.linalg.solve(xx/count + RIDGE*torch.eye(xx.shape[-1],device='cuda'),xy/count)
                 .squeeze(-1).float() for name,(xx,xy) in sums.items()}


def apply(pred, signals, w):
    shaped = w.repeat_interleave(DAY,dim=0).unsqueeze(0).unsqueeze(2)
    coefficients = shaped.unbind(dim=-1)
    typical,mean,slope,*analog = signals
    result = pred + coefficients[0] + (typical-pred)*coefficients[1] + mean*coefficients[2] + slope*coefficients[3]
    for value,weight in zip(analog,coefficients[4:]):
        result.addcmul_(value,weight)
    return result


@torch.inference_mode()
def evaluate(model, frames, issues, analog, parameters, p95):
    sums = torch.zeros(len(parameters)+1,4,device='cuda',dtype=torch.float64)
    high_total = 0
    for x,i,p in zip(frames.split(base.BATCH),issues.split(base.BATCH),forecast_batched(model,frames[:,:L])):
        y = x[:,L:]
        high = y > p95
        high_total += high.sum().item()
        predictions = [p]+[apply(p,analog.prepare(i,mode),coef) for mode,coef in parameters.items()]
        for j,estimate in enumerate(predictions):
            error = estimate-y
            sq = error.square()
            sums[j,0].add_(sq.sum(dtype=torch.float64))
            sums[j,1].add_(error.abs().sum(dtype=torch.float64))
            sums[j,2].add_((sq*high).sum(dtype=torch.float64))
            sums[j,3].add_((sq*~high).sum(dtype=torch.float64))
    total = frames[:,L:].numel()
    return {key:dict(mse=mse/total,mae=mae/total,high_mse=high/high_total,
                     ordinary_mse=ordinary/(total-high_total))
            for key,(mse,mae,high,ordinary) in zip(['xlinear',*parameters],sums.tolist())}


def model_for(seed,narrow=False):
    width = base.WIDTH
    try:
        if narrow:
            base.WIDTH = 1024
        net = base.make_model(seed).eval()
    finally:
        base.WIDTH = width
    path = WORK/'traffic-calendar'/'seed-2025'/'narrow'/'checkpoint.pt' if narrow else (
        WORK/'traffic-main-innovation'/f'seed-{seed}.pt'
    )
    state = torch.load(path,weights_only=True,map_location='cpu')
    assert state['seed']==seed
    net.load_state_dict(state['model'])
    return net,hashlib.sha256(path.read_bytes()).hexdigest()


def pass_gate(scores):
    old, daily, new = (scores[k] for k in ('xlinear','daily','weekly'))
    return new['mse'] <= .995*old['mse'] and new['mse'] <= daily['mse']-.001 and new['mae'] <= old['mae']


def trial(seed, frames, issue, analog, p95, cut, hold, narrow=False):
    net,sha = model_for(seed,narrow)
    folded = base.TiledFoldedXLinear(net,256)
    v,q = frames['val'],issue['val']
    coefficients = fit(folded,v[:cut],q[:cut],analog)
    scored = evaluate(folded,v[hold:],q[hold:],analog,coefficients,p95)
    result = dict(seed=seed,width=1024 if narrow else 2048,checkpoint_hash=sha,
                  validation=scored,gate_passed=pass_gate(scored),coefficients={k:w.tolist() for k,w in coefficients.items()})
    print(json.dumps(result),flush=True)
    return net,folded,result,coefficients


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    values, phases, bounds = load_inputs()
    dates = pd.to_datetime(pd.read_csv(DATA,usecols=['date'])['date']).to_numpy()
    hours = torch.as_tensor(dates.astype('datetime64[h]').astype(np.int64),device='cuda')
    assert (hours[1:]>hours[:-1]).all() and torch.equal((hours+3*DAY).remainder(168), phases)
    train_end = bounds['train'][1]
    table = templates(values,phases,train_end)['week_median']
    p95 = torch.quantile(values[:train_end],.95,dim=0)
    analog = Analogs(values,phases,hours,table)
    frames = windows(values,bounds)
    issue = {key:torch.arange(a+L-1,b-H,device='cuda') for key,(a,b) in bounds.items()}
    assert all(len(frames[k])==len(issue[k]) for k in frames)
    cutoff = len(issue['val'])*2//3
    holdout = cutoff+H-1
    assert cutoff-1+H<=holdout
    net,tiled,pilot,coef = trial(2025,frames,issue,analog,p95,cutoff,holdout)
    report = dict(gpu=torch.cuda.get_device_name(),precision='fp32 TF32 disabled',weeks_modelled=1,
                  history_available_hours=192,forecast_horizon=H,train_end=train_end,
                  validation_fit_windows=cutoff,validation_holdout_windows=len(issue['val'])-holdout,
                  primary_trial=pilot,alert_threshold='train per-sensor 95th percentile',
                  retrospective='original Traffic test period already used for other analyses')
    if pilot['gate_passed']:
        report['trials']=[]
        for seed in SEEDS:
            if seed!=2025:
                net,tiled,pilot,coef = trial(seed,frames,issue,analog,p95,cutoff,holdout)
            pilot['test'] = evaluate(tiled,frames['test'],issue['test'],analog,coef,p95)
            bench = {}
            for n in (1,16):
                model = base.FoldedXLinear(net) if n==1 else tiled
                clock = issue['val'][holdout::23][:n].contiguous()
                sample = frames['val'][holdout::23][:n,:L].contiguous()
                methods = dict(xlinear=model, weekly=lambda x:apply(model(x),analog.prepare(clock,'weekly'),coef['weekly']))
                bench[str(n)] = base.benchmark(methods,sample,41)
            pilot['timing']=bench
            report['trials'].append(pilot)
            print('TEST',seed,json.dumps(pilot['test']),flush=True)
        _,narrow_model,narrow,narrow_coef = trial(2025,frames,issue,analog,p95,cutoff,holdout,narrow=True)
        pass_against_full = pass_gate({'xlinear':report['primary_trial']['validation']['xlinear'],
                                      'daily':narrow['validation']['daily'],
                                      'weekly':narrow['validation']['weekly']})
        narrow['gate_against_full']=pass_against_full
        if pass_against_full:
            narrow['test'] = evaluate(narrow_model,frames['test'],issue['test'],analog,narrow_coef,p95)
        report['narrow_width_probe']=narrow
    (RUN/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


if __name__ == '__main__':
    main()
