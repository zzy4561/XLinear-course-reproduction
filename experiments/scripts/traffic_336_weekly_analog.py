import hashlib
import json

import pandas as pd
import torch

import traffic_calendar_diagnostic as calendar
import traffic_seasonal_analogs as seasonal
import run_traffic_336_train as previous
from benchmark_analogs_graph import Replay

WORK, DATA, base = previous.WORK, previous.DATA, previous.base
L,H,SEED = 96,336,previous.SEED
RUN = WORK/'traffic-336-weekly-analog'
calendar.H=H
seasonal.H=H
seasonal.DAYS=H//24


class CausalAnalogs(seasonal.Analogs):
    @torch.inference_mode()
    def prepare(self, issue, mode):
        ahead = self.hours[issue,None] + self.forecast_offsets
        typical = self.table[(ahead+72).remainder(168)]
        recent, available = self.known(self.hours[issue,None]+self.recent_offsets,issue)
        current = self.residual[recent].masked_fill(~available[...,None],0)
        mean = current.sum(dim=1) / available.sum(dim=1,keepdim=True).clamp_min(1)
        recent_short = current[:,-4:].sum(dim=1)/available[:,-4:].sum(dim=1,keepdim=True).clamp_min(1)
        common = (typical,mean[:,None,:],(recent_short-mean)[:,None,:])
        if mode=='common':
            return common
        period = 168 if mode=='weekly' else 24
        lag = self.forecast_offsets.add(period-1).div(period,rounding_mode='floor')*period
        expected = ahead-lag
        ids, valid = self.known(expected,issue)
        innovation=(self.series[ids]-typical).masked_fill(~valid[...,None],0)
        ref, can_use = self.known(self.hours[issue,None]+self.recent_offsets-period,issue)
        legal = available & can_use
        x = current.masked_fill(~legal[...,None],0).clamp(-4,4)
        z = self.residual[ref].masked_fill(~legal[...,None],0).clamp(-4,4)
        agreement = ((x*z).sum(dim=1)/(x.square().sum(dim=1)*z.square().sum(dim=1)+1e-5).sqrt()).clamp(0,1)
        agreement = agreement.masked_fill(legal.sum(dim=1,keepdim=True)<12,0)
        return (*common,innovation,innovation*agreement[:,None,:])


@torch.inference_mode()
def score(net, frames, issue, analog, fitted, p95):
    keys=['xlinear',*fitted]
    scores=torch.zeros(len(keys),2,4,device='cuda',dtype=torch.float64)
    tallies=torch.zeros(2,2,device='cuda',dtype=torch.int64)
    chunk=base.BATCH
    for raw,i,p in zip(frames.split(chunk),issue.split(chunk),seasonal.forecast_batched(net,frames[:,:L])):
        y=raw[:,L:]
        actual=y.reshape(len(raw),2,168,-1)
        high=actual>p95
        tallies[:,0].add_(high.sum(dim=(0,2,3)))
        tallies[:,1].add_((~high).sum(dim=(0,2,3)))
        estimates=[p]+[seasonal.apply(p,analog.prepare(i,method),coef) for method,coef in fitted.items()]
        for k,estimate in enumerate(estimates):
            err=estimate.reshape_as(actual)-actual
            sq=err.square()
            scores[k,:,0].add_(sq.sum(dim=(0,2,3),dtype=torch.float64))
            scores[k,:,1].add_(err.abs().sum(dim=(0,2,3),dtype=torch.float64))
            scores[k,:,2].add_((sq*high).sum(dim=(0,2,3),dtype=torch.float64))
            scores[k,:,3].add_((sq*~high).sum(dim=(0,2,3),dtype=torch.float64))
    def build(row,counts):
        m,a,hi,lo=row.tolist()
        high_n, ordinary_n=counts.tolist()
        total=high_n+ordinary_n
        return dict(mse=m/total,mae=a/total,high_mse=hi/high_n,ordinary_mse=lo/ordinary_n)
    return {name:dict(overall=build(values.sum(dim=0),tallies.sum(dim=0)),
                       week_1=build(values[0],tallies[0]),week_2=build(values[1],tallies[1]))
            for name,values in zip(keys,scores)}


def advances(week, original):
    return (week['overall']['mse'] <= original['overall']['mse']*.995 and
            week['overall']['mae'] <= original['overall']['mae'] and
            week['week_2']['mse']<=original['week_2']['mse']*1.01)


def get_model(width):
    prior=base.WIDTH
    try:
        base.WIDTH=width
        return previous.make_model()
    finally:
        base.WIDTH=prior


def load(path,width):
    net=get_model(width)
    state=torch.load(path,weights_only=True,map_location='cpu')
    assert state['seed']==SEED
    net.load_state_dict(state['model'])
    return net.eval(),dict(epoch=state['epoch'],sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def run_trial(net, frames, clock, analog, cutoff, hold, p95):
    tile=base.TiledFoldedXLinear(net,256)
    val,vis=frames['val'],clock['val']
    fitted=seasonal.fit(tile,val[:cutoff],vis[:cutoff],analog)
    results=score(tile,val[hold:],vis[hold:],analog,fitted,p95)
    return tile,fitted,dict(validation=results,coefficients={key:v.tolist() for key,v in fitted.items()})


def train_narrow(frames,path):
    net=get_model(1024)
    split={name:(v[:,:L],v[:,L:]) for name,v in frames.items() if name in ('train','val')}
    path_log=RUN/'narrow-train.jsonl'
    with path_log.open('x',encoding='utf-8') as file:
        def log(row):
            line=json.dumps(row,allow_nan=False)
            print(line,file=file,flush=True)
            print(line,flush=True)
        log(dict(event='start',seed=SEED,epochs=3,width=1024,horizon=H,batch=base.BATCH,
                 t_ff=previous.TEMPORAL_WIDTH,c_ff=previous.VARIABLE_WIDTH))
        base.train_model(net,split,SEED,3,path,log)


@torch.inference_mode()
def runtime(old,new,frames,issue,hold,analog,w):
    report={}
    for batch in (1,16):
        first=base.FoldedXLinear(old) if batch==1 else base.TiledFoldedXLinear(old,256)
        second=base.FoldedXLinear(new) if batch==1 else base.TiledFoldedXLinear(new,256)
        x=frames['val'][hold::13][:batch,:L].contiguous()
        t=issue['val'][hold::13][:batch].contiguous()
        x_check=frames['val'][hold+1::13][:batch,:L].contiguous()
        t_check=issue['val'][hold+1::13][:batch].contiguous()
        def proposed(x,clock):
            return seasonal.apply(second(x),analog.prepare(clock,'weekly'),w)
        f1=Replay(lambda x,_:first(x),x)
        f2=Replay(proposed,x,t)
        torch.testing.assert_close(f1(x_check),first(x_check),atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(f2(x_check,t_check),proposed(x_check,t_check),atol=1e-6,rtol=1e-5)
        methods=dict(old_eager=first,new_eager=lambda x:proposed(x,t),
                     old_graph=f1,new_graph=lambda x:f2(x,t))
        times=base.benchmark(methods,x,41)
        for key in ('old_graph','new_graph'):
            del times[key]['peak_extra_mib']
        report[str(batch)]=times
        del methods,f1,f2
    return report


def save(report):
    (RUN/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


def main():
    torch.backends.cuda.matmul.allow_tf32=False
    if (RUN/'results.json').exists():
        raise FileExistsError(RUN/'results.json')
    values,phase,bounds=calendar.load_inputs()
    dates=pd.to_datetime(pd.read_csv(DATA,usecols=['date'])['date']).to_numpy()
    hours=torch.as_tensor(dates.astype('datetime64[h]').astype('int64'),device='cuda')
    assert torch.equal((hours+72).remainder(168),phase) and (hours.diff()>0).all()
    assert (hours.diff()==1).all(), 'The Traffic time axis has gaps: explicitly align targets before running.'
    template=calendar.templates(values,phase,bounds['train'][1])['week_median']
    p95=torch.quantile(values[:bounds['train'][1]],.95,dim=0)
    frames=calendar.windows(values,bounds)
    issue={key:torch.arange(a+L-1,b-H,device='cuda') for key,(a,b) in bounds.items()}
    assert all(len(f)==len(issue[key]) for key,f in frames.items())
    analog=CausalAnalogs(values,phase,hours,template)
    w=analog.forecast_offsets
    weekly_relative=w-(w+167)//168*168
    assert (weekly_relative<=0).all() and weekly_relative[167]==0 and weekly_relative[168]==-167
    assert weekly_relative[-1]==0 and torch.equal(weekly_relative[:168],weekly_relative[168:])
    cal=len(issue['val'])//2
    hold=cal+H-1
    report=dict(seed=SEED,horizon=H,history_available_hours=192,precision='fp32 TF32 disabled',
                validation_fit_windows=cal,validation_holdout_windows=len(issue['val'])-hold,
                test_windows=len(issue['test']),device=torch.cuda.get_device_name(),
                scope='previously examined Traffic test period; equivalent eager/graph GPU forward and correction timing; excludes network retrieval',
                weekly_max_observed_relative_offset=int(weekly_relative.max()),
                weekly_min_observed_relative_offset=int(weekly_relative.min()))
    full,checkpoint=load(previous.CHECKPOINT,2048)
    tiled,coef,parent=run_trial(full,frames,issue,analog,cal,hold,p95)
    parent['checkpoint']=checkpoint
    parent['gate_passed']=advances(parent['validation']['weekly'],parent['validation']['xlinear'])
    report['full']=parent
    print('FULL VALIDATION',json.dumps({k:v['overall'] for k,v in parent['validation'].items()}),'GATE',parent['gate_passed'],flush=True)
    if not parent['gate_passed']:
        save(report)
        return
    parent['test']=score(tiled,frames['test'],issue['test'],analog,coef,p95)
    print('FULL TEST',json.dumps(parent['test']),flush=True)
    save(report)
    narrow_path=RUN/'narrow-seed-2028.pt'
    del tiled
    torch.cuda.empty_cache()
    train_narrow(frames,narrow_path)
    torch.backends.cuda.matmul.allow_tf32=False
    narrow,checkpoint=load(narrow_path,1024)
    tiled,coef,trial=run_trial(narrow,frames,issue,analog,cal,hold,p95)
    trial['checkpoint']=checkpoint
    trial['gate_against_full']=advances(trial['validation']['weekly'],parent['validation']['xlinear'])
    report['narrow']=trial
    print('NARROW VALIDATION',json.dumps({k:v['overall'] for k,v in trial['validation'].items()}),'GATE',trial['gate_against_full'],flush=True)
    if trial['gate_against_full']:
        trial['test']=score(tiled,frames['test'],issue['test'],analog,coef,p95)
        print('NARROW TEST',json.dumps(trial['test']),flush=True)
        save(report)
        trial['timing']=runtime(full,narrow,frames,issue,hold,analog,coef['weekly'])
        print('TIMING',json.dumps(trial['timing']),flush=True)
    save(report)


if __name__=='__main__':
    main()
