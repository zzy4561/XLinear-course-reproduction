import json

import torch
from torch import nn

from traffic_calendar_diagnostic import RUN, L, H, base, load_inputs, templates, windows
from run_traffic_calendar_eval import make_variant

DAYS = H // 24


class CalibratedResidual(nn.Module):
    def __init__(self, net, table):
        super().__init__()
        self.net = net
        self.register_buffer('table', table)
        self.register_buffer('coefficients', torch.zeros(DAYS, 5, device=table.device))

    def parts(self, x, clock):
        history = self.table[clock[:, :L]].neg_().add_(x)
        residual = self.net(history).reshape(len(x), DAYS, 24, -1)
        seasonal = self.table[clock[:, L:]].reshape_as(residual)
        recent = history[:, -24:]
        avg = recent.mean(dim=1)[:, None, None, :]
        peak = recent.amax(dim=1).clamp_min_(0)[:, None, None, :]
        return residual, seasonal, avg, peak

    def forward(self, x, clock):
        r, seasonal, avg, peak = self.parts(x, clock)
        intercept, r_scale, s_scale, avg_scale, peak_scale = self.coefficients.T[:, None, :, None, None]
        r.mul_(1 + r_scale).addcmul_(seasonal, 1 + s_scale)
        r.add_(intercept).addcmul_(avg, avg_scale).addcmul_(peak, peak_scale)
        return r.reshape(len(x), H, -1)


@torch.inference_mode()
def fit(model, raw, clock):
    gram = torch.zeros(DAYS, 5, 5, device='cuda', dtype=torch.float64)
    cross = torch.zeros(DAYS, 5, 1, device='cuda', dtype=torch.float64)
    count = 0
    for w, t in zip(raw.split(base.BATCH), clock.split(base.BATCH)):
        r, s, avg, peak = model.parts(w[:, :L].contiguous(), t)
        elements = torch.stack((torch.ones_like(r), r, s, avg.expand_as(r), peak.expand_as(r)), dim=-1)
        z = elements.transpose(0, 1).reshape(DAYS, -1, 5)
        target = (w[:, L:].reshape_as(r) - r - s).transpose(0, 1).reshape(DAYS, -1, 1)
        gram.add_(z.mT @ z)
        cross.add_(z.mT @ target)
        count += z.shape[1]
    lam = torch.diag(torch.tensor([0, .001, .001, .001, .001], device='cuda', dtype=torch.float64))
    means = torch.linalg.solve(gram / count + lam, cross / count).squeeze(-1)
    model.coefficients.copy_(means.float())


@torch.inference_mode()
def scores(model, raw, clock):
    totals = torch.zeros(3, 2, device='cuda', dtype=torch.float64)
    for w, t in zip(raw.split(base.BATCH), clock.split(base.BATCH)):
        x, y = w[:, :L].contiguous(), w[:, L:]
        r, s, avg, peak = model.parts(x, t)
        intercept, r_scale, s_scale, avg_scale, peak_scale = model.coefficients.T[:, None, :, None, None]
        fixed = r * (1+r_scale) + s * (1+s_scale) + intercept + avg*avg_scale + peak*peak_scale
        for i, output in enumerate((r+s, fixed)):
            e = output.reshape_as(y) - y
            totals[i, 0] += e.square().sum(dtype=torch.float64)
            totals[i, 1] += e.abs().sum(dtype=torch.float64)
    return {key: {'mse': v[0], 'mae': v[1]}
            for key, v in zip(('calendar','calibrated'), (totals / raw[:, L:].numel()).tolist())}


@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32 = False
    values, phases, bounds = load_inputs()
    table = templates(values, phases, bounds['train'][1])['week_median']
    raw = windows(values, bounds)
    clock = {k: phases[a:b].unfold(0,L+H,1) for k,(a,b) in bounds.items()}
    cut = len(raw['val'])*2//3
    evaluation_start = cut + H - 1
    trials = []
    for seed in (2025, 2026, 2027):
        net, _ = make_variant(seed, 'calendar')
        model = CalibratedResidual(base.TiledFoldedXLinear(net, 256), table)
        fit(model, raw['val'][:cut], clock['val'][:cut])
        # Check the measured forward returns the same formula used for scoring.
        smp = raw['val'][:2,:L].contiguous()
        stamp = clock['val'][:2]
        r,s,avg,peak = model.parts(smp,stamp)
        ce,rc,sc,ac,pc = model.coefficients.T[:, None, :, None, None]
        y = r * (1+rc) + s * (1+sc) + ce + avg*ac + peak*pc
        torch.testing.assert_close(y.reshape_as(model(smp,stamp)), model(smp,stamp), rtol=1e-5, atol=1e-6)
        val = scores(model, raw['val'][evaluation_start:], clock['val'][evaluation_start:])
        trial = dict(seed=seed, validation=val, coefficients=model.coefficients.cpu().tolist())
        improves = all(val['calibrated'][metric] < val['calendar'][metric] for metric in ('mse','mae'))
        if improves:
            trial['exploratory_test'] = scores(model, raw['test'], clock['test'])
        trials.append(trial)
        print(json.dumps(trial), flush=True)
    result = dict(method='small ridge correction via predicted residual, weekly template, trailing 24h residual mean and positive max',
                  evaluation_type='exploratory: original test trends already known; coefficients fitted only on earlier validation windows',
                  fit_windows=cut, heldout_val_windows=len(raw['val'])-evaluation_start, trials=trials)
    (RUN/'peak-calibration.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8')


if __name__ == '__main__':
    run()
