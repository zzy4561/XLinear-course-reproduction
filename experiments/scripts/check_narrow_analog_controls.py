import json
import pandas as pd
import statistics
import torch

from traffic_calendar_diagnostic import DATA,L,H,base,load_inputs,templates,windows
from traffic_seasonal_analogs import RUN,DAY,DAYS,RIDGE,Analogs,apply,design,forecast_batched
from traffic_analogs_narrow import load_narrow
from check_weekly_analog_controls import read_week


@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32=False
    existing=json.loads((RUN/'narrow-extension.json').read_text())
    design_run=json.loads((RUN/'results.json').read_text())
    vals,phase,bounds=load_inputs()
    dates=pd.to_datetime(pd.read_csv(DATA,usecols=['date'])['date']).to_numpy()
    hours=torch.as_tensor(dates.astype('datetime64[h]').astype('int64'),device='cuda')
    analog=Analogs(vals,phase,hours,templates(vals,phase,bounds['train'][1])['week_median'])
    frames=windows(vals,bounds)
    issue={key:torch.arange(a+L-1,b-H,device='cuda') for key,(a,b) in bounds.items()}
    pivot=design_run['validation_fit_windows']
    hold=pivot+H-1
    records=[]
    for tr in existing['trials']:
        seed=tr['seed']
        net,_=load_narrow(seed)
        model=base.TiledFoldedXLinear(net,256)
        moments=torch.zeros(2,DAYS,device='cuda',dtype=torch.float64)
        xx=torch.zeros(DAYS,5,5,device='cuda',dtype=torch.float64)
        xy=torch.zeros(DAYS,5,1,device='cuda',dtype=torch.float64)
        cal=frames['val'][:pivot]
        n_count=len(cal)*DAY*cal.shape[-1]
        for x,i,p in zip(cal.split(base.BATCH),issue['val'][:pivot].split(base.BATCH),forecast_batched(model,cal[:,:L])):
            y=x[:,L:]-p
            previous=read_week(analog,i)-p
            moments[0].add_(previous.square().reshape(len(p),DAYS,DAY,-1).sum(dim=(0,2,3),dtype=torch.float64))
            moments[1].add_((previous*y).reshape(len(p),DAYS,DAY,-1).sum(dim=(0,2,3),dtype=torch.float64))
            a=design(p,analog.prepare(i,'weekly')[:-1]).reshape(len(p),DAYS,DAY,-1,5).transpose(0,1).reshape(DAYS,-1,5)
            b=y.reshape(len(p),DAYS,DAY,-1).transpose(0,1).reshape(DAYS,-1,1)
            xx.add_(a.mT@a)
            xy.add_(a.mT@b)
        blend=(moments[1]/moments[0]).clamp(0,1).float().repeat_interleave(DAY).view(1,H,1)
        no_interaction=torch.linalg.solve(xx/n_count+RIDGE*torch.eye(5,device='cuda'),xy/n_count).squeeze(-1).float()
        full=torch.tensor(tr['coefficients']['weekly'],device='cuda')
        record={'seed':seed,'coefficients_blend':blend[0,::DAY,0].tolist()}
        for split,start in [('val',hold),('test',0)]:
            subset=frames[split][start:]
            totals=torch.zeros(3,2,device='cuda',dtype=torch.float64)
            for x,i,p in zip(subset.split(base.BATCH),issue[split][start:].split(base.BATCH),forecast_batched(model,subset[:,:L])):
                y=x[:,L:]
                signal=analog.prepare(i,'weekly')
                for j,n in enumerate((torch.lerp(p,read_week(analog,i),blend),
                                      apply(p,signal[:-1],no_interaction),apply(p,signal,full))):
                    delta=n-y
                    totals[j,0].add_(delta.square().sum(dtype=torch.float64))
                    totals[j,1].add_(delta.abs().sum(dtype=torch.float64))
            record[split]={mode:dict(mse=m,mae=a) for mode,(m,a) in zip(
                ('static_blend','weekly_without_interaction','weekly_with_interaction'),(totals/subset[:,L:].numel()).tolist())}
        records.append(record)
        print(seed,json.dumps(record['test']),flush=True)
    summaries={mode:{m:statistics.mean(r['test'][mode][m] for r in records) for m in ('mse','mae')}
               for mode in records[0]['test']}
    (RUN/'narrow_week_controls.json').write_text(json.dumps(dict(trials=records,test_mean=summaries,
        scope='post-hoc ablation; coefficients always fit before embargo from validation only, test period previously examined'),
        indent=2,allow_nan=False),encoding='utf-8')
    print('summary',json.dumps(summaries),flush=True)


if __name__ == '__main__':
    run()
