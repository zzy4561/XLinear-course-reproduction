import json
import pandas as pd
import torch

from traffic_calendar_diagnostic import DATA,L,H,base,load_inputs,templates,windows
from traffic_seasonal_analogs import RUN,Analogs,model_for,forecast_batched

DAY,DAYS=24,4


def read_week(a,issue):
    hours = a.hours[issue,None]+a.forecast_offsets-168
    idx, valid = a.known(hours,issue)
    fallback = a.table[(hours+72).remainder(168)]
    return torch.where(valid[...,None],a.series[idx],fallback)


@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32=False
    result=json.loads((RUN/'results.json').read_text())
    values,phase,bounds=load_inputs()
    d=pd.to_datetime(pd.read_csv(DATA,usecols=['date'])['date']).to_numpy()
    hours=torch.as_tensor(d.astype('datetime64[h]').astype('int64'),device='cuda')
    analog=Analogs(values,phase,hours,templates(values,phase,bounds['train'][1])['week_median'])
    segments=windows(values,bounds)
    issue={name:torch.arange(a+L-1,b-H,device='cuda') for name,(a,b) in bounds.items()}
    cut=result['validation_fit_windows']
    hold=cut+H-1
    net,_=model_for(2025)
    tiled=base.TiledFoldedXLinear(net,256)
    conform=torch.zeros(2,DAYS,device='cuda',dtype=torch.float64)
    cal=segments['val'][:cut]
    for frame,clock,baseline in zip(cal.split(base.BATCH),issue['val'][:cut].split(base.BATCH),forecast_batched(tiled,cal[:,:L])):
        target=frame[:,L:]
        delta=read_week(analog,clock)-baseline
        conform[0].add_(delta.square().reshape(len(frame),DAYS,DAY,-1).sum(dim=(0,2,3),dtype=torch.float64))
        conform[1].add_(((target-baseline)*delta).reshape(len(frame),DAYS,DAY,-1).sum(dim=(0,2,3),dtype=torch.float64))
    mixing=(conform[1]/conform[0]).clamp(0,1).float()
    weights=mixing.repeat_interleave(DAY).view(1,H,1)
    output=dict(weights=mixing.tolist(),seed=2025,methods=['same_time_last_week_only','validation_fitted_convex_blend'])
    for split,start in [('val',hold),('test',0)]:
        part=segments[split][start:]
        totals=torch.zeros(2,2,device='cuda',dtype=torch.float64)
        for frame,clock,baseline in zip(part.split(base.BATCH),issue[split][start:].split(base.BATCH),
                                        forecast_batched(tiled,part[:,:L])):
            target=frame[:,L:]
            model_week=read_week(analog,clock)
            for i,est in enumerate((model_week,torch.lerp(baseline,model_week,weights))):
                r=est-target
                totals[i,0].add_(r.square().sum(dtype=torch.float64))
                totals[i,1].add_(r.abs().sum(dtype=torch.float64))
        output[split]={name:dict(mse=m,mae=a) for name,(m,a) in zip(output['methods'],(totals/part[:,L:].numel()).tolist())}
    (RUN/'same_week_controls.json').write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(output),flush=True)


if __name__ == '__main__':
    run()
