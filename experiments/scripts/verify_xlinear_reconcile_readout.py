"""Check the standalone inference readout against the experiment and the projection identity."""

import json

import torch

from probe_xlinear_traffic_reconcile import Models, WORK, base, calibration, prepare
from xlinear_common_mode_readout import CommonModeReadout


@torch.inference_mode()
def verify(domain, horizon, seed):
    original,_,values,parts,offset,hours,end=prepare(domain,horizon,seed,False)
    model=base.TiledFoldedXLinear(original,256)
    m=Models(values,hours,end,offset)
    w=calibration(m,model,values,parts['select'],offset,horizon)[-1].repeat_interleave(horizon//4)
    q=m.basis[-1]
    readout=CommonModeReadout(q,m.templates[0],m.weights[-1],w).eval()
    result={}
    for name in ('later_1','later_2'):
        i=parts[name][[0,1,len(parts[name])//2,len(parts[name])-1]]
        x=values[i[:,None]+offset[:96]]
        native=model(x)
        agg=m.forecast(i)[-1]
        expected=native+((agg-native@q)*w[None,:,None])@q.T
        y=readout(native,x,hours[i])
        torch.testing.assert_close(y,expected,atol=7e-6,rtol=1e-5)
        diff=y-native
        nullspace=diff-(diff@q)@q.T
        torch.testing.assert_close(nullspace,torch.zeros_like(nullspace),atol=4e-6,rtol=0)
        untouched_tensor=m.residual_rows[:,i[-1]+1:].clone()
        m.residual_rows[:,i[-1]+1:]+=1000
        torch.testing.assert_close(m.forecast(i)[-1],agg,atol=0,rtol=0)
        m.residual_rows[:,i[-1]+1:]=untouched_tensor
        result[name]=dict(out_of_sample_aggregate_max_abs=(agg-readout.aggregate_forecast(x,hours[i])).abs().max().item(),
                          native_prediction_plus_readout_max_abs=(y-expected).abs().max().item(),
                          change_in_orthogonal_complement_max_abs=nullspace.abs().max().item(),
                          future_value_perturbation_changed_aggregate=False)
    print(domain,horizon,result,flush=True)
    return result


if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=False
    report={f'{domain}_{horizon}':verify(domain,horizon,seed)
            for domain,horizon,seed in [('traffic',96,2025),('traffic',336,2028),('electricity',96,2025)]}
    path=WORK.parent/'outputs'/'xlinear-common-mode-readout-verification.json'
    path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
