import json
from pathlib import Path
import torch

from traffic_calendar_diagnostic import WORK, L, H, base, load_inputs, windows
from traffic_peak_objective import snapshot, advances

RUN = WORK / 'traffic-peak-objective'


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    data, _, bounds = load_inputs()
    p95 = torch.quantile(data[:bounds['train'][1]],.95,dim=0)
    samples = windows(data,bounds)['val']
    model = base.make_model(2025).eval()
    paths = [WORK/'traffic-main-innovation'/'seed-2025.pt',RUN/'candidate.pt']
    states = [torch.load(path,weights_only=True,map_location='cpu')['model'] for path in paths]
    methods = []
    for state in states:
        model.load_state_dict(state)
        methods.append(base.TiledFoldedXLinear(model,256))
    fit_n = 2*len(samples)//3
    hold_start = fit_n+H-1
    ab = torch.zeros(2,device='cuda',dtype=torch.float64)
    for win in samples[:fit_n].split(base.BATCH):
        x,y = win[:,:L].contiguous(),win[:,L:]
        anchor = methods[0](x)
        difference = methods[1](x)-anchor
        ab[0].add_(difference.square().sum(dtype=torch.float64))
        ab[1].add_(((anchor-y)*difference).sum(dtype=torch.float64))
    alpha = (-ab[1]/ab[0]).clamp(0,1).item()
    info = dict(analysis_type='post-hoc rescue on the validation partition; alpha fit only before a horizon embargo',
                mix_weight=alpha, fit_windows=fit_n, holdout_windows=len(samples)-hold_start)
    baseline = snapshot(methods[0],samples[hold_start:],p95)
    info['baseline'] = baseline
    if alpha > 0:
        candidate = lambda x: torch.lerp(methods[0](x),methods[1](x),alpha)
        info['output_blend'] = snapshot(candidate,samples[hold_start:],p95)
        # A parameter average is the deployable version because it still takes one forward pass.
        model.load_state_dict({name:torch.lerp(value,states[1][name],alpha)
                               for name,value in states[0].items()})
        merged = base.TiledFoldedXLinear(model,256)
        averaged = snapshot(merged,samples[hold_start:],p95)
        info['weight_interpolation'] = averaged
        if advances(averaged,baseline) and averaged['high_mse'] < baseline['high_mse']:
            test = windows(data,bounds)['test']
            info['exploratory_test'] = {'baseline':snapshot(methods[0],test,p95),'weight_interpolation':snapshot(merged,test,p95)}
    (RUN/'rescue.json').write_text(json.dumps(info,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(info),flush=True)


if __name__ == '__main__':
    main()
