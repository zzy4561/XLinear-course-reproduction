import hashlib
import json
import math
import statistics
from types import SimpleNamespace

import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

from traffic_calendar_diagnostic import WORK,base,templates,windows
from traffic_seasonal_analogs import Analogs,VARIANTS,DAY,DAYS,RIDGE,design,apply

RUN=WORK/'ett-weekly-transfer'
REPO=WORK/'XLinear-course-reproduction'
L=H=96
SEEDS=(2025,2026,2027)
CONFIG={'ETTh1':(512,128,.2),'ETTh2':(256,64,.4)}


def load_data(dataset):
    path=REPO/'dataset'/f'{dataset}.csv'
    a=pd.read_csv(path)
    hours=torch.as_tensor(pd.to_datetime(a.pop('date')).to_numpy().astype('datetime64[h]').astype('int64'),device='cuda')
    assert (hours.diff()==1).all() and a.columns[-1]=='OT'
    cutoff=8640
    x=a.to_numpy()
    scaled=StandardScaler().fit(x[:cutoff]).transform(x)
    x=torch.as_tensor(scaled,device='cuda',dtype=torch.float32)
    phase=(hours+72).remainder(168)
    bounds=dict(val=(cutoff-L,11520),test=(11520-L,14400))
    blocks=windows(x,bounds)
    issue={key:torch.arange(a+L-1,b-H,device='cuda') for key,(a,b) in bounds.items()}
    test_n=len(blocks['test'])//32*32
    blocks['test']=blocks['test'][:test_n]
    issue['test']=issue['test'][:test_n]
    target=x[:,-1:]
    typical=templates(target,phase,cutoff)['week_median']
    return blocks,issue,Analogs(target,phase,hours,typical),hashlib.sha256(path.read_bytes()).hexdigest()


def load_net(dataset,seed):
    d,t,drop=CONFIG[dataset]
    args=SimpleNamespace(seq_len=L,pred_len=H,d_model=d,enc_in=7,c_ff=7,t_ff=t,usenorm=1,
                         embed_dropout=0.,head_dropout=drop,t_dropout=0.,c_dropout=0.,features='MS')
    model=base.XLinear.Model(args).cuda().eval()
    if seed==2025:
        matches=list((REPO/'checkpoints').glob(f'*_XLinear_{dataset}_ftMS_*/checkpoint.pth'))
    else:
        matches=list((WORK/'ett-stability-checkpoints').glob(f'{dataset}_96_96_seed_{seed}_XLinear_*/checkpoint.pth'))
    assert len(matches)==1,matches
    model.load_state_dict(torch.load(matches[0],weights_only=True,map_location='cpu'))
    return model,hashlib.sha256(matches[0].read_bytes()).hexdigest()


@torch.inference_mode()
def fit(model,frames,issue,analog):
    sums={name:(torch.zeros(DAYS,k,k,device='cuda',dtype=torch.float64),
                torch.zeros(DAYS,k,1,device='cuda',dtype=torch.float64)) for name,k in VARIANTS.items()}
    for block,clock in zip(frames.split(32),issue.split(32)):
        p=model(block[:,:L].contiguous())
        r=block[:,L:,-1:] - p
        y=r.reshape(len(p),DAYS,DAY,1).transpose(0,1).reshape(DAYS,-1,1)
        for kind,k in VARIANTS.items():
            x=design(p,analog.prepare(clock,kind)).reshape(len(p),DAYS,DAY,1,k).transpose(0,1).reshape(DAYS,-1,k)
            g,b=sums[kind]
            g.add_(x.mT@x)
            b.add_(x.mT@y)
    count=len(frames)*DAY
    return {kind:torch.linalg.solve(g/count+RIDGE*torch.eye(g.shape[-1],device='cuda'),b/count).squeeze(-1).float()
            for kind,(g,b) in sums.items()}


@torch.inference_mode()
def score(model,frames,issues,analog,coefs):
    keys=['xlinear',*coefs]
    result=torch.zeros(len(keys),2,device='cuda',dtype=torch.float64)
    for block,clock in zip(frames.split(32),issues.split(32)):
        p=model(block[:,:L].contiguous())
        y=block[:,L:,-1:]
        for k,estimate in enumerate([p]+[apply(p,analog.prepare(clock,kind),val) for kind,val in coefs.items()]):
            e=y-estimate
            result[k,0].add_(e.square().sum(dtype=torch.float64))
            result[k,1].add_(e.abs().sum(dtype=torch.float64))
    return {name:dict(mse=mse,mae=mae) for name,(mse,mae) in zip(keys,(result/(len(frames)*H)).tolist())}


def main():
    torch.backends.cuda.matmul.allow_tf32=False
    report=dict(scope='transfer of the correction recipe only; native author checkpoints per dataset, each correction refitted from early validation; known ETTh test partitions',
                seeds=SEEDS,horizon=H,sets={})
    reference=json.loads((WORK.parent/'outputs'/'ett-reproduction-review'/'official-three-seed-summary.json').read_text())
    for name in CONFIG:
        blocks,issue,a,hash_=load_data(name)
        cut=len(blocks['val'])*2//3
        suffix=cut+H-1
        results=[]
        ref={row['seed']:row for row in reference['official'][name]['runs']}
        for seed in SEEDS:
            model,digest=load_net(name,seed)
            coefs=fit(model,blocks['val'][:cut],issue['val'][:cut],a)
            validation=score(model,blocks['val'][suffix:],issue['val'][suffix:],a,coefs)
            test=score(model,blocks['test'],issue['test'],a,coefs)
            for metric in ('mse','mae'):
                assert math.isclose(test['xlinear'][metric],ref[seed][metric],abs_tol=1e-6),(name,seed,metric,test['xlinear'],ref[seed])
            row=dict(seed=seed,checkpoint_sha256=digest,validation=validation,test=test,weekly_coefficients=coefs['weekly'].tolist())
            results.append(row)
            print(name,seed,json.dumps(test),flush=True)
        summary={split:{name2:{metric:statistics.mean(t[split][name2][metric] for t in results)
                                for metric in ('mse','mae')} for name2 in results[0][split]}
                 for split in ('validation','test')}
        report['sets'][name]=dict(data_sha256=hash_,calibration_windows=cut,validation_windows=len(blocks['val'])-suffix,
                                  test_windows=len(blocks['test']),trials=results,summary=summary)
    (RUN/'transfer.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
