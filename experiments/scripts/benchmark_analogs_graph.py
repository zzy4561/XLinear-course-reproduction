import json
import pandas as pd
import torch

from traffic_calendar_diagnostic import DATA, L, H, base, load_inputs, templates, windows
from traffic_seasonal_analogs import RUN, Analogs, apply, model_for
from traffic_analogs_narrow import load_narrow


class Replay:
    def __init__(self, call, sample, clock=None):
        self.inputs = sample.clone()
        self.clock = None if clock is None else clock.clone()
        self.graph = torch.cuda.CUDAGraph()
        caller = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        side.wait_stream(caller)
        with torch.cuda.stream(side):
            for _ in range(4):
                call(self.inputs,self.clock)
        caller.wait_stream(side)
        with torch.cuda.graph(self.graph):
            self.output = call(self.inputs,self.clock)

    def __call__(self, x, clock=None):
        self.inputs.copy_(x)
        if self.clock is not None:
            self.clock.copy_(clock)
        self.graph.replay()
        return self.output.clone()


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    saved = json.loads((RUN/'narrow-extension.json').read_text())
    original = json.loads((RUN/'results.json').read_text())
    values,phase,bounds=load_inputs()
    times=pd.to_datetime(pd.read_csv(DATA,usecols=['date'])['date']).to_numpy()
    hours=torch.as_tensor(times.astype('datetime64[h]').astype('int64'),device='cuda')
    table=templates(values,phase,bounds['train'][1])['week_median']
    analog=Analogs(values,phase,hours,table)
    lo,hi=bounds['val']
    raw=windows(values,{'val':(lo,hi)})['val']
    issue=torch.arange(lo+L-1,hi-H,device='cuda')
    hold=original['validation_fit_windows']+H-1
    trials=[]
    for t in saved['trials']:
        if 'test' not in t:
            continue
        seed=t['seed']
        old,_=model_for(seed)
        narrow,_=load_narrow(seed)
        coeff=torch.tensor(t['coefficients']['weekly'],device='cuda')
        results={}
        for n in (1,16):
            baseline=base.FoldedXLinear(old) if n==1 else base.TiledFoldedXLinear(old,256)
            compact=base.FoldedXLinear(narrow) if n==1 else base.TiledFoldedXLinear(narrow,256)
            sample=raw[hold::23][:n,:L].contiguous()
            clock=issue[hold::23][:n].contiguous()
            def ready(x,t):
                return apply(compact(x),analog.prepare(t,'weekly'),coeff)
            old_graph=Replay(lambda x,_:baseline(x),sample)
            new_graph=Replay(ready,sample,clock)
            other=raw[hold+1::23][:n,:L].contiguous()
            different=issue[hold+1::23][:n].contiguous()
            torch.testing.assert_close(old_graph(other),baseline(other),rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(new_graph(other,different),ready(other,different),rtol=1e-5,atol=1e-6)
            methods=dict(old_eager=baseline,weekly_eager=lambda x:ready(x,clock),
                         old_graph=old_graph,weekly_graph=lambda x:new_graph(x,clock))
            records=base.benchmark(methods,sample,41)
            results[str(n)]={k:{x:v for x,v in info.items() if x!='peak_extra_mib'} for k,info in records.items()}
            del methods,old_graph,new_graph
        trials.append(dict(seed=seed,timing=results))
        print(seed,json.dumps(results),flush=True)
    data=dict(trials=trials, scope='static shape GPU replay; inputs/issue copies and graph output clone included; excludes network retrieval',
              precision='FP32 TF32 disabled',samples_per_configuration=41)
    (RUN/'cuda-graph-timing.json').write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')


if __name__ == '__main__':
    main()
