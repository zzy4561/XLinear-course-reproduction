"""Reconcile original Traffic forecasts with independently forecast common modes."""

import argparse
import hashlib
import json

import pandas as pd
import torch

from traffic_calendar_diagnostic import DATA, WORK, base, load_inputs, templates
from train_electricity_analogs import build as ecl_model, checkpoint as ecl_checkpoint, load as load_ecl


RANK = 8
METHODS = ('native', 'seasonal_only', 'direct_ridge', 'random_groups', 'seasonal_residual_modes')
BATCH = 16


def continuous(hours, indices, offsets):
    selection=torch.cat([(hours[j[:,None]+offsets]==hours[j,None]+offsets).all(1) for j in indices.split(512)])
    return indices[selection]


def prepare(domain,horizon,seed,include_test):
    if domain=='electricity':
        _,_,analog,n=load_ecl()
        values,hours=analog.series,analog.hours
        train,validation=n['train'],n['train']+n['val']
        net,path=ecl_model(seed,96),ecl_checkpoint(seed,96)
    else:
        values,_,bounds=load_inputs()
        train,validation=bounds['train'][1],bounds['val'][1]
        dates=pd.to_datetime(pd.read_csv(DATA,usecols=['date']).date)
        hours=torch.as_tensor(dates.to_numpy().astype('datetime64[h]').astype('int64'),device='cuda')
        phase=torch.as_tensor((dates.dt.dayofweek*24+dates.dt.hour).to_numpy(),device='cuda')
        assert torch.equal(phase,(hours+72).remainder(168))
        if horizon==96:
            base.HORIZON=96
            net=base.make_model(seed)
            path=WORK/'traffic-main-innovation'/f'seed-{seed}.pt'
        else:
            import run_traffic_336_train as original
            original.SEED=seed
            net=original.make_model()
            path=original.CHECKPOINT if seed==2028 else WORK/'traffic-reconciliation-336'/f'seed-{seed}.pt'
    state=torch.load(path,weights_only=True,map_location='cpu')
    net.load_state_dict(state['model'])
    net.eval()
    offset=torch.arange(-95,horizon+1,device='cuda')
    start,end=train-1,validation-horizon
    cut1,cut2=(int(i*(end-start))+start for i in (.4,.7))
    val=continuous(hours,torch.arange(start,end,device='cuda'),offset)
    parts={'select':val[val<cut1],'later_1':val[(val>=cut1+horizon-1)&(val<cut2)],
           'later_2':val[val>=cut2+horizon-1]}
    if include_test:
        origins=torch.arange(validation-1,len(values)-horizon,device='cuda')
        parts['test']=continuous(hours,origins,offset)
    assert min(map(len,parts.values()))>50
    return net,path,values,parts,offset,hours,train


def history_data(values,hours,end,offset):
    phase=(hours+72).remainder(168)
    weekly = templates(values, phase, end)['week_mean']
    i=torch.arange(95,end-(len(offset)-96),device='cuda')
    return phase,weekly,continuous(hours,i,offset)


def subspaces(values,phase,weekly,end):
    x=(values[:end]-weekly[phase[:end]]).double()
    eig,v=torch.linalg.eigh((x.T @ x)/len(x))
    principal=v[:,-RANK:].flip(1).contiguous().float()
    rng=torch.Generator(device='cuda').manual_seed(917)
    order=torch.randperm(values.shape[1],generator=rng,device='cuda')
    equal=torch.nn.functional.one_hot(order.remainder(RANK),RANK).float()
    equal=equal / equal.square().sum(0).sqrt()
    for q in (principal,equal):
        torch.testing.assert_close(q.T @ q,torch.eye(RANK,device='cuda'),atol=2e-6,rtol=1e-5)
    return principal,equal,(eig[-RANK:].sum()/eig.sum()).item()


def design(rows,indices,offset):
    return rows[indices[:,None]+offset].permute(2,0,1)


def fit(rows, train, history, future):
    gram=torch.zeros(RANK,97,97,device='cuda',dtype=torch.float64)
    rhs=torch.zeros(RANK,97,len(future),device='cuda',dtype=torch.float64)
    for idx in train.split(512):
        x,y=design(rows,idx,history).double(),design(rows,idx,future).double()
        x=torch.cat((x,torch.ones_like(x[...,:1])),dim=-1)
        gram += x.transpose(1,2) @ x
        rhs += x.transpose(1,2) @ y
    penalty=.02*gram.diagonal(dim1=-2,dim2=-1).clone().clamp_min(1e-10)
    penalty[...,-1]=0
    return torch.linalg.solve(gram+torch.diag_embed(penalty),rhs).float()


class Models:
    def __init__(self,values,hours,end,offset):
        phase,weekly,train=history_data(values,hours,end,offset)
        modes,random,self.train_variance_fraction=subspaces(values,phase,weekly,end)
        self.forecast_rows=torch.stack((values@modes, values@random))
        self.templates=torch.stack((weekly@modes,weekly@random))
        self.seasonal_rows=self.templates[:,phase]
        residual=self.forecast_rows-self.seasonal_rows
        self.residual_rows=residual
        self.basis=(modes,modes,random,modes)
        self.hist,self.future=offset[:96],offset[96:]
        self.weights=[None,fit(self.forecast_rows[0],train,self.hist,self.future),
                      fit(residual[1],train,self.hist,self.future),fit(residual[0],train,self.hist,self.future)]
        self.fit_windows=len(train)

    def forecast(self,index):
        t=index[:,None]+self.future
        weather=self.seasonal_rows[:,t]
        assert self.hist.max()==0
        estimates=[weather[0]]
        for j,(src,w) in enumerate(zip((self.forecast_rows[0], self.residual_rows[1],self.residual_rows[0]),self.weights[1:])):
            x=design(src,index,self.hist)
            x=torch.cat((x,torch.ones_like(x[...,:1])),dim=-1)
            prediction=(x@w).permute(1,2,0)
            if j>0:
                prediction=prediction+weather[1 if j==1 else 0]
            estimates.append(prediction)
        return estimates


def calibration(models,model,values,origins,offset,horizon):
    pairs=torch.zeros(4,2,4,device='cuda',dtype=torch.float64)
    for i in origins.split(BATCH):
        x,y=values[i[:,None]+offset[:96]],values[i[:,None]+offset[96:]]
        native=model(x)
        for j,(estimate,q) in enumerate(zip(models.forecast(i),models.basis)):
            delta=(estimate-native@q).unflatten(1,(4,horizon//4))
            residual=((y-native)@q).unflatten(1,(4,horizon//4))
            pairs[j,0]+=(delta*residual).sum((0,2,3),dtype=torch.float64)
            pairs[j,1]+=delta.square().sum((0,2,3),dtype=torch.float64)
    return (pairs[:,0]/pairs[:,1].clamp_min(1e-12)).clamp(0,1).float()


@torch.inference_mode()
def run(domain,horizon,seed,include_test):
    torch.backends.cuda.matmul.allow_tf32=False
    original,path,values,parts,offset,hours,train=prepare(domain,horizon,seed,include_test)
    model=base.TiledFoldedXLinear(original,256)
    models=Models(values,hours,train,offset)
    weight=calibration(models,model,values,parts['select'],offset,horizon)
    hweights=weight.repeat_interleave(horizon//4,dim=-1)
    dest={}
    for name in ('test',) if include_test else ('later_1','later_2'):
        metrics=torch.zeros(len(METHODS),2,horizon//24,device='cuda',dtype=torch.float64)
        channel=torch.zeros(len(METHODS),2,values.shape[1],device='cuda',dtype=torch.float64)
        diagnostic=torch.zeros(5,device='cuda',dtype=torch.float64)
        per_origin=[]
        idx=parts[name]
        for i in idx.split(BATCH):
            x,y=values[i[:,None]+offset[:96]],values[i[:,None]+offset[96:]]
            p=model(x)
            residual=p-y
            by_origin=[]
            def record(j,e):
                day=e.unflatten(1,(horizon//24,24))
                squared,absolute=day.square(),day.abs()
                metrics[j,0]+=squared.sum((0,2,3),dtype=torch.float64)
                metrics[j,1]+=absolute.sum((0,2,3),dtype=torch.float64)
                channel[j,0]+=squared.sum((0,1,2),dtype=torch.float64)
                channel[j,1]+=absolute.sum((0,1,2),dtype=torch.float64)
                if include_test:
                    by_origin.append(squared.mean((1,2,3),dtype=torch.float64))
            record(0,residual)
            for j,(aggregate,basis,w) in enumerate(zip(models.forecast(i),models.basis,hweights)):
                projected=p@basis
                adj=(aggregate-projected)*w[None,:,None]
                if j==3:
                    q_truth=y@basis
                    initial=(projected-q_truth).square().sum(dtype=torch.float64)
                    corrected=(projected+adj-q_truth).square().sum(dtype=torch.float64)
                    diagnostic[0]+=initial
                    diagnostic[1]+=corrected
                    diagnostic[2]+=(aggregate-q_truth).square().sum(dtype=torch.float64)
                    equivalence=(residual+adj@basis.T).square().sum(dtype=torch.float64)-residual.square().sum(dtype=torch.float64)
                    torch.testing.assert_close(equivalence,corrected-initial,rtol=3e-4,atol=.02)
                if j==2:
                    diagnostic[3]+=(residual@basis).square().sum(dtype=torch.float64)
                record(1+j,residual+adj@basis.T)
            diagnostic[4]+=residual.square().sum(dtype=torch.float64)
            if include_test:
                sample=torch.stack(by_origin,dim=-1)
                per_origin.append((sample[:,-1:]-sample[:,:-1]).cpu())
        values_=(metrics/(len(idx)*24*values.shape[1])).tolist()
        scores={k:dict(mse=sum(m)/len(m),mae=sum(a)/len(a),mse_by_day=m,mae_by_day=a)
                for k,(m,a) in zip(METHODS,values_)}
        sensor=(channel/(len(idx)*horizon)).tolist()
        for k,(m,a) in zip(METHODS,sensor):
            scores[k]['mse_by_channel']=m
            scores[k]['mae_by_channel']=a
        d=diagnostic.tolist()
        dest[name]=dict(windows=len(idx),scores=scores,hindsight_mode_max_mse_frac=d[0]/d[4],
                        hindsight_random_max_mse_frac=d[3]/d[4],independent_mode_relative_mse=d[2]/d[0],
                        combined_mode_relative_mse=d[1]/d[0])
        if include_test:
            dest[name]['paired_mse_difference_by_origin']=dict(zip(METHODS[:-1],torch.cat(per_origin).T.tolist()))
        print(horizon,name,'oracle',round(d[0]/d[4],5),'mode ratio',round(d[2]/d[0],5),
              [(k,round(v['mse'],6),round(v['mae'],6)) for k,v in scores.items()],flush=True)
    winner=METHODS[-1]
    passed=all(s[winner]['mse']<=.995*s[k]['mse'] and s[winner]['mae']<=s[k]['mae']
               for s in [a['scores'] for a in dest.values()] for k in METHODS[:-1])
    with path.open('rb') as file:
        sha = hashlib.file_digest(file,'sha256').hexdigest()
    return dict(domain=domain,horizon=horizon,seed=seed,history=96,checkpoint_sha256=sha,train_windows=models.fit_windows,
                calibration_windows=len(parts['select']),rank=RANK,blend={m:w.tolist() for m,w in zip(METHODS[1:],weight)},
                train_anomaly_variance_fraction=models.train_variance_fraction,blocks=dest,passed=passed,
                test_labels_used=include_test)


def seeds_for(domain,horizon):
    return (2028,2026,2027) if domain=='traffic' and horizon==336 else (2025,2026,2027)


def evidence_path(domain,horizon,seed,phase):
    return WORK.parent/'outputs'/f'xlinear-{domain}-reconcile-{horizon}-{seed}-{phase}.json'


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--domain',choices=('traffic','electricity'),default='traffic')
    p.add_argument('--horizons',nargs='+',choices=(96,336),type=int,default=[96,336])
    p.add_argument('--seeds',nargs='+',type=int)
    p.add_argument('--test',action='store_true')
    args=p.parse_args()
    for h in args.horizons:
        if args.domain=='electricity' and h!=96:
            p.error('Electricity transfer is registered at 96 steps.')
        locked=seeds_for(args.domain,h)
        if args.test:
            checks=[evidence_path(args.domain,h,seed,'validation') for seed in locked]
            if not all(path.is_file() for path in checks) or sum(json.loads(path.read_text())['passed'] for path in checks)<2:
                p.error(f'At least two of the three validation seeds must pass for {args.domain} {h}.')
        for seed in args.seeds or locked:
            result=run(args.domain,h,seed,args.test)
            path=evidence_path(args.domain,h,seed,'test' if args.test else 'validation')
            path.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
            torch.cuda.empty_cache()
