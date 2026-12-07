import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from traffic_calendar_diagnostic import WORK,base,templates
from traffic_seasonal_analogs import Analogs,apply,design,DAY,DAYS,RIDGE
from benchmark_analogs_graph import Replay

RUN=WORK/'electricity-analog'
DATA=RUN/'electricity.csv'
SHA='7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad'
H=96
LOOK=192
EPOCHS=3
BATCH=16
LR=2e-4
SEEDS=(2025,2026,2027)


def load():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest()==SHA
    frame=pd.read_csv(DATA)
    dates=pd.to_datetime(frame.pop('date'))
    hours=torch.as_tensor(dates.to_numpy().astype('datetime64[h]').astype(np.int64),device='cuda')
    phase=(hours+72).remainder(168)
    calendar=torch.as_tensor((dates.dt.dayofweek*24+dates.dt.hour).to_numpy(),device='cuda')
    assert torch.equal(phase,calendar) and (hours.diff()==1).all()
    cols=[x for x in frame.columns if x!='OT']+['OT']
    x=frame[cols].to_numpy()
    assert x.shape==(26304,321)
    train_end=int(len(frame)*.7)
    test_n=int(len(frame)*.2)
    val_end=len(frame)-test_n
    normalized=StandardScaler().fit(x[:train_end]).transform(x)
    data=torch.as_tensor(normalized,device='cuda',dtype=torch.float32)
    assert torch.isfinite(data).all()
    bounds=dict(train=(0,train_end),val=(train_end-LOOK,val_end),test=(val_end-LOOK,len(data)))
    examples={key:data[a:b].unfold(0,LOOK+H,1).transpose(1,2) for key,(a,b) in bounds.items()}
    issue={key:torch.arange(a+LOOK-1,b-H,device='cuda') for key,(a,b) in bounds.items()}
    assert all(len(examples[k])==len(issue[k]) for k in bounds)
    typical=templates(data,phase,train_end)['week_median']
    return examples,issue,Analogs(data,phase,hours,typical),dict(train=train_end,val=val_end-train_end,test=test_n)


def build(seed,history):
    base.random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg=SimpleNamespace(seq_len=history,pred_len=H,d_model=2048,enc_in=321,t_ff=512,c_ff=32,
                        usenorm=1,c_dropout=.1,t_dropout=.2,head_dropout=.2,embed_dropout=.2,features='M')
    return base.XLinear.Model(cfg).cuda()


def checkpoint(seed,history):
    return RUN/f'seed-{seed}-lookback-{history}.pt'


@torch.inference_mode()
def validate(model,frame,history):
    model.eval()
    total=torch.zeros(2,device='cuda',dtype=torch.float64)
    for batch in frame.split(BATCH):
        err=model(batch[:,LOOK-history:LOOK].contiguous()) - batch[:,LOOK:]
        total[0]+=err.square().sum(dtype=torch.float64)
        total[1]+=err.abs().sum(dtype=torch.float64)
    return (total/frame[:,LOOK:].numel()).tolist()


def train(seed,history,blocks):
    model=build(seed,history)
    ckpt=checkpoint(seed,history)
    log=RUN/f'seed-{seed}-lookback-{history}.jsonl'
    with log.open('x',encoding='utf-8') as log_file:
        def emit(event):
            row=json.dumps(event,allow_nan=False)
            print(row,file=log_file,flush=True)
            print(row,flush=True)
        emit(dict(event='start',seed=seed,history=history,epochs=EPOCHS,batch=BATCH,lr=LR))
        torch.backends.cuda.matmul.allow_tf32=True
        raw=blocks['train']
        steps=len(raw)//BATCH
        optimizer=torch.optim.Adam(model.parameters(),lr=torch.tensor(LR,device='cuda'),
                                   fused=True,capturable=True)
        stream=torch.cuda.Stream()
        rng=torch.Generator(device='cuda').manual_seed(seed)
        graph=None
        best=float('inf')
        started=time.perf_counter()
        def step(x,y):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
                loss=F.mse_loss(model(x),y)
            loss.backward()
            optimizer.step()
            return loss.detach()

        for epoch in range(1,EPOCHS+1):
            model.train()
            order=torch.randperm(len(raw),device='cuda',generator=rng)[:steps*BATCH]
            batches=order.split(BATCH)
            losses=[]
            if graph is None:
                default=torch.cuda.current_stream()
                stream.wait_stream(default)
                with torch.cuda.stream(stream):
                    for idx in batches[:3]:
                        row=raw[idx]
                        losses.append(step(row[:,LOOK-history:LOOK],row[:,LOOK:]))
                    row=raw[batches[3]]
                    static_x,static_y=row[:,LOOK-history:LOOK],row[:,LOOK:]
                default.wait_stream(stream)
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    static_loss=step(static_x,static_y)
                batches=batches[3:]
            for idx in batches:
                row=raw[idx]
                static_x.copy_(row[:,LOOK-history:LOOK])
                static_y.copy_(row[:,LOOK:])
                graph.replay()
                losses.append(static_loss.clone())
            train_mse=torch.stack(losses).mean().item()
            vm,va=validate(model,blocks['val'],history)
            updates=int(next(iter(optimizer.state.values()))['step'].item())
            assert updates==steps*epoch
            if vm<best:
                best=vm
                torch.save(dict(seed=seed,history=history,epoch=epoch,val_mse=best,
                                model={k:w.cpu() for k,w in model.state_dict().items()}),ckpt)
            emit(dict(event='epoch',seed=seed,history=history,epoch=epoch,updates=updates,
                      train_mse=train_mse,val_mse=vm,val_mae=va,seconds=time.perf_counter()-started))
        emit(dict(event='complete',seed=seed,history=history,epoch=EPOCHS,steps=EPOCHS*steps,
                  sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest()))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--seeds',nargs='+',type=int,default=[2025])
    args=parser.parse_args()
    blocks,_,_,rows=load()
    print('ELECTRICITY',json.dumps(dict(timestamp_splits=rows,windows={k:len(v) for k,v in blocks.items()})),flush=True)
    for seed in args.seeds:
        for history in (96,192):
            train(seed,history,blocks)
            torch.cuda.empty_cache()
