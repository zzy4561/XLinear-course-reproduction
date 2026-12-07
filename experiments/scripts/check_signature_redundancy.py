import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from traffic_signature_probe import DATA, RUN, LOOK, area, lead_product, load_inputs, make_features, templates, time_splits

WORK = Path(__file__).resolve().parent
OUT = WORK.parent / 'outputs'


@torch.inference_mode()
def run():
    values, phase, bounds = load_inputs()
    dates = pd.to_datetime(pd.read_csv(DATA, usecols=['date'])['date']).to_numpy()
    indices = time_splits(bounds, dates)['val']
    sample_ids = torch.linspace(0, len(indices)-1, 96, device='cuda').round().long()
    sample = indices[sample_ids]
    state = torch.load(RUN/'probe-state.pt', weights_only=True)
    train_end = bounds['train'][1]
    profile = templates(values, phase, train_end)['week_median'][phase]
    residual = values - profile
    residual /= residual[:train_end].std(dim=0).clamp_min(.01)
    chosen, weight = state['neighbor_ids'].cuda(), state['neighbor_weights'].cuda()

    ref = residual.unfold(0, LOOK, 1)[sample - LOOK + 1]
    u = ref[:, chosen, :]
    v = ref.unsqueeze(2)
    v_shift = v[..., 0] - v.mean(dim=-1)
    u_shift = u[..., 0] - u.mean(dim=-1)
    correction = (v_shift * (u[..., -1] - u[..., 0]) - u_shift * (v[..., -1] - v[..., 0]))/(LOOK-1)
    a_direct = area(u,v)/(LOOK-1)
    a_from_lag = (lead_product(u,v,1)+correction)*.5
    torch.testing.assert_close(a_direct,a_from_lag,atol=1e-5,rtol=1e-5)

    x, _, _ = make_features(values,profile,residual,state['threshold'].cuda(),sample,chosen,weight)
    x = x.double()
    mean = x.mean(dim=0)
    normalized = (x-mean)/x.std(dim=0).clamp_min(1e-8)
    lag1, signature = normalized[:,14], normalized[:,17]
    cov = torch.corrcoef(torch.stack((lag1,signature)))[0,1].item()
    shared = normalized[:,:16]
    beta = torch.linalg.lstsq(shared.cpu(), signature.cpu(), driver='gelsd').solution.cuda()
    unexplained = signature - shared@beta
    result = json.loads((RUN/'results.json').read_text(encoding='utf-8'))
    result['redundancy_diagnostic'] = dict(
        validation_issue_hours_used=len(sample), eligible_examples_used=len(signature),
        area_reconstructed_from_mean_centered_lag1_and_endpoint_terms=True,
        max_algebra_check_error=(a_direct-a_from_lag).abs().max().item(),
        validation_correlation_area_vs_lag1=cov,
        validation_explained_area_variance_from_common_features=1-unexplained.square().mean().item()/signature.square().mean().item(),
        standardized_model_area_coefficient=state['fits']['area'][0][-1].item()
    )
    output_json = OUT/'traffic-signature-onset-results.json'
    output_json.write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    evidence = OUT/'traffic-signature-onset-evidence.zip'
    with zipfile.ZipFile(evidence,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.write(RUN/'decision.md','decision.md')
        z.write(WORK/'traffic_signature_probe.py','traffic_signature_probe.py')
        z.write(WORK/'check_signature_redundancy.py','check_signature_redundancy.py')
        z.write(WORK/'traffic_calendar_diagnostic.py','traffic_calendar_diagnostic.py')
        z.write(output_json,output_json.name)
    with zipfile.ZipFile(evidence) as z:
        assert z.testzip() is None and len(z.infolist()) == 5
    print(json.dumps(result['redundancy_diagnostic'],indent=2), flush=True)


if __name__ == '__main__':
    run()
