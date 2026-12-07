import copy
import json
import pandas as pd
import torch

from traffic_336_weekly_analog import RUN,DATA,H,L,base,calendar,seasonal,CausalAnalogs,previous,load,Replay


@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32=False
    record=json.loads((RUN/'results.json').read_text())
    assert record['narrow']['gate_against_full']
    old,_=load(previous.CHECKPOINT,2048)
    new,_=load(RUN/'narrow-seed-2028.pt',1024)
    values,phase,bounds=calendar.load_inputs()
    d=pd.to_datetime(pd.read_csv(DATA,usecols=['date'])['date']).to_numpy()
    hours=torch.as_tensor(d.astype('datetime64[h]').astype('int64'),device='cuda')
    table=calendar.templates(values,phase,bounds['train'][1])['week_median']
    full=CausalAnalogs(values,phase,hours,table)
    half=copy.copy(full)
    half.forecast_offsets=full.forecast_offsets[:168]
    coeff=torch.tensor(record['narrow']['coefficients']['weekly'],device='cuda')
    v=calendar.windows(values,bounds)['val']
    a,b=bounds['val']
    issue=torch.arange(a+L-1,b-H,device='cuda')
    cut=record['validation_fit_windows']+H-1
    result={}
    validation_max=0
    for n in (1,16):
        previous_forward=base.FoldedXLinear(old) if n==1 else base.TiledFoldedXLinear(old,256)
        compact=base.FoldedXLinear(new) if n==1 else base.TiledFoldedXLinear(new,256)
        x=v[cut::13][:n,:L].contiguous()
        t=issue[cut::13][:n].contiguous()
        def direct(q,clock):
            return seasonal.apply(compact(q),full.prepare(clock,'weekly'),coeff)
        def reuse(q,clock):
            p=compact(q)
            shared=half.prepare(clock,'weekly')
            for w in (0,1):
                block=p[:,168*w:168*(w+1)]
                block.copy_(seasonal.apply(block,shared,coeff[7*w:7*(w+1)]))
            return p
        sample=v[cut:cut+64,:L].contiguous()
        times=issue[cut:cut+64].contiguous()
        for a,b in zip(sample.split(n),times.split(n)):
            raw,merged=direct(a,b),reuse(a,b)
            torch.testing.assert_close(merged,raw,atol=1e-6,rtol=1e-5)
            validation_max=max(validation_max,(merged-raw).abs().max().item())
        orig_graph=Replay(lambda q,_:previous_forward(q),x)
        reuse_graph=Replay(reuse,x,t)
        different=v[cut+1::13][:n,:L].contiguous()
        different_clock=issue[cut+1::13][:n].contiguous()
        torch.testing.assert_close(reuse_graph(different,different_clock),direct(different,different_clock),
                                   atol=1e-6,rtol=1e-5)
        methods=dict(old_eager=previous_forward,original_correction_eager=lambda q:direct(q,t),
                     shared_week_eager=lambda q:reuse(q,t),
                     old_graph=orig_graph,shared_week_graph=lambda q:reuse_graph(q,t))
        result[str(n)]=base.benchmark(methods,x,41)
        for key in ('old_graph','shared_week_graph'):
            del result[str(n)][key]['peak_extra_mib']
        del methods,orig_graph,reuse_graph
    artifact=dict(equivalence_max_abs=validation_max, equivalence_test_windows=64,repetitions=41,
                  context='identical weekly signal buffers reused for both forecast weeks; each week retains its own correction coefficients',
                  timing=result)
    (RUN/'buffer-reuse.json').write_text(json.dumps(artifact,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(artifact),flush=True)


if __name__ == '__main__':
    run()
