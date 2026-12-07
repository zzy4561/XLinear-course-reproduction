import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from traffic_calendar_diagnostic import DATA, WORK, base, load_inputs, templates

RUN = WORK / 'traffic-signature'
LOOK = 12
LEADS = 6
NEIGHBORS = 4
ASSOCIATION_LAGS = (1, 2, 3)
REGULARIZATION = 1e-3
POSITIVE_GATE = 0.005


def area(u, v):
    u = u - u[..., :1]
    v = v - v[..., :1]
    return 0.5 * (u[..., :-1] * v.diff(dim=-1) - v[..., :-1] * u.diff(dim=-1)).sum(dim=-1)


def lead_product(u, v, lag):
    u = u - u.mean(dim=-1, keepdim=True)
    v = v - v.mean(dim=-1, keepdim=True)
    return (u[..., :-lag] * v[..., lag:] - v[..., :-lag] * u[..., lag:]).mean(dim=-1)


def select_neighbors(train):
    best = None
    for step in ASSOCIATION_LAGS:
        older, later = train[:-step], train[step:]
        older = F.normalize(older - older.mean(dim=0), dim=0)
        later = F.normalize(later - later.mean(dim=0), dim=0)
        association = later.T @ older
        best = association if best is None else torch.maximum(best, association)
    best.fill_diagonal_(-torch.inf)
    values, ids = best.topk(NEIGHBORS, dim=1)
    return ids, values.softmax(dim=1)


def time_splits(bounds, full_dates):
    hours = full_dates.astype('datetime64[h]').astype(np.int64)
    gaps = np.r_[0, np.cumsum(np.diff(hours) != 1)]
    ends = {}
    for name, (a, b) in bounds.items():
        indices = np.arange(a + base.HISTORY - 1, b - LEADS - 1, dtype=np.int64)
        indices = indices[gaps[indices + LEADS + 1] == gaps[indices - LOOK + 1]]
        if name == 'train':
            indices = np.sort(np.random.default_rng(2025).choice(indices, len(indices)//3, replace=False))
        ends[name] = torch.as_tensor(indices, device='cuda')
    return ends


def make_features(values, profile, residual, high, ends, ids, weights):
    raw_windows = values.unfold(0, LOOK, 1)
    r_windows = residual.unfold(0, LOOK, 1)
    x_parts, target_parts, time_parts = [], [], []
    future_clock = torch.arange(1, LEADS+1, device=values.device)
    K = weights[None, :, :]
    for time in ends.split(64):
        eligible = (values[time] <= high) & (values[time - 1] <= high)
        offset = time - LOOK + 1
        r = r_windows[offset]
        n = r[:, ids, :]
        reference = r.unsqueeze(2)
        expected = profile[time[:, None]+future_clock[None, :]]
        one_ahead = time[:, None] + future_clock[None, :]
        is_high = values > high
        episode = is_high[one_ahead] & is_high[one_ahead+1] & ~is_high[one_ahead-1] & ~is_high[one_ahead-2]
        any_onset = episode.any(dim=1)
        lead = episode.to(torch.int8).argmax(dim=1) + 1
        lead = torch.where(any_onset, lead, 0)
        feature = [
            values[time]-high, raw_windows[offset].amax(dim=-1)-high,
            r[..., -1], r.mean(dim=-1), r.std(dim=-1),
            r[..., -1]-r[..., -4], r[..., -1]-r[..., 0], r[..., -4:].amax(dim=-1),
            expected.amax(dim=1)-high, expected.mean(dim=1)-high, expected[:, 0]-high,
            (n[..., -1]*K).sum(dim=-1),
            ((n[..., -1]-n[..., -4])*K).sum(dim=-1),
            ((n[..., -1]-n[..., 0])*K).sum(dim=-1),
            (lead_product(n, reference, 1)*K).sum(dim=-1),
            (lead_product(n, reference, 2)*K).sum(dim=-1),
            (lead_product(n, reference, 3)*K).sum(dim=-1),
            (area(n, reference)*K).sum(dim=-1)/(LOOK-1)
        ]
        x_parts.append(torch.stack(feature, dim=-1)[eligible])
        target_parts.append(lead[eligible].to(torch.int8))
        time_parts.append(time[:, None].expand_as(eligible)[eligible].to(torch.int32))
    return torch.cat(x_parts), torch.cat(target_parts), torch.cat(time_parts)


def fit(x, lead):
    y = (lead > 0).float()
    bias = torch.logit(y.mean()).detach().clone().requires_grad_()
    w = torch.zeros(x.shape[1], device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, bias], max_iter=28, line_search_fn='strong_wolfe',
                                  tolerance_grad=1e-6, tolerance_change=1e-9)
    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(x @ w + bias, y) + REGULARIZATION*w.square().sum()/2
        loss.backward()
        return loss
    optimizer.step(closure)
    return w.detach(), bias.detach()


def performance(prediction, lead, threshold):
    y = lead > 0
    alarm = prediction >= threshold
    return dict(examples=len(y), positives=int(y.sum()), base_rate=float(y.mean()),
                average_precision=float(average_precision_score(y, prediction)),
                auroc=float(roc_auc_score(y, prediction)),
                brier=float(np.mean((prediction-y)**2, dtype=np.float64)),
                alert_rate=float(alarm.mean()), precision=float(y[alarm].mean()), recall=float(alarm[y].mean()),
                recall_1_to_3_hours=float(alarm[(lead > 0) & (lead <= 3)].mean()),
                recall_4_to_6_hours=float(alarm[lead >= 4].mean()))


def blocked_ap(predictions, labels, issue_times):
    start = np.flatnonzero(np.r_[True, np.diff(issue_times//48) != 0, True])
    paired_deltas = []
    for a,b in zip(start[:-1],start[1:]):
        y = labels[a:b] > 0
        if y.any() and (~y).any():
            paired_deltas.append(average_precision_score(y,predictions['area'][a:b]) -
                                 average_precision_score(y,predictions['ordinary'][a:b]))
    scores = np.asarray(paired_deltas)
    draws = np.random.default_rng(2027).choice(scores, size=(3000, len(scores)), replace=True).mean(axis=1)
    return dict(blocks=len(scores), mean_paired_ap_delta=float(scores.mean()),
                interval_95=list(map(float,np.quantile(draws,[.025,.975]))))


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    ordered = torch.tensor([0.,1.,1.])
    other = torch.tensor([0.,0.,1.])
    assert area(ordered,other).item() == .5 and area(other,ordered).item() == -.5
    assert area(ordered,ordered).item() == 0
    values, phase, bounds = load_inputs()
    dates = pd.to_datetime(pd.read_csv(DATA, usecols=['date'])['date']).to_numpy()
    ends = time_splits(bounds, dates)
    train_end = bounds['train'][1]
    profile = templates(values, phase, train_end)['week_median'][phase]
    raw_residual = values - profile
    residual = raw_residual/raw_residual[:train_end].std(dim=0).clamp_min(.01)
    ids, weights = select_neighbors(residual[:train_end])
    threshold = torch.quantile(values[:train_end], .95, dim=0)
    print('Outcomes and sensor pairs fixed', {name:len(t) for name,t in ends.items()}, flush=True)
    train_x, train_y, _ = make_features(values, profile, residual, threshold, ends['train'], ids, weights)
    mu, std = train_x.mean(dim=0), train_x.std(dim=0).clamp_min(1e-4)
    train_x.sub_(mu).div_(std)
    assert torch.isfinite(train_x).all()
    variants = {'ordinary': list(range(17)), 'area': list(range(16))+[17], 'both': list(range(18))}
    parameter_sets = {}
    for name, ids_features in variants.items():
        parameter_sets[name] = fit(train_x[:, ids_features].contiguous(), train_y)
        print('Fitted', name, len(train_y), flush=True)
    del train_x, train_y
    records, cutoff = {}, {}
    for split in ('val','test'):
        raw, lead, t = make_features(values, profile, residual, threshold, ends[split], ids, weights)
        raw.sub_(mu).div_(std)
        lead, t = lead.cpu().numpy(), t.cpu().numpy()
        prediction = {}
        records[split] = {}
        for variant, ids_features in variants.items():
            w,bias = parameter_sets[variant]
            result = torch.sigmoid(raw[:,ids_features] @ w + bias).cpu().numpy()
            prediction[variant] = result
            if split == 'val':
                cutoff[variant] = float(np.quantile(result,.95))
            records[split][variant] = performance(result,lead,cutoff[variant])
        records[split]['paired_daily_diagnostic'] = blocked_ap(prediction,lead,t)
        print(split, json.dumps(records[split]), flush=True)
        del raw, lead, t
    advances = all(records[sp]['area']['average_precision']-records[sp]['ordinary']['average_precision']>=POSITIVE_GATE and
                   records[sp]['area']['brier']-records[sp]['ordinary']['brier']<=.001 for sp in ('val','test'))
    result = dict(gate_passed=advances, primary_ap_delta_requirement=POSITIVE_GATE,
                  analysis_scope='retrospective; original Traffic test period has been used for earlier forecast analyses',
                  features=variants, model='L2 logistic regression', lookback=LOOK,
                  onset={'horizons':LEADS,'per_sensor_train_quantile':.95,'minimum_high_hours':2,'minimum_prior_below_hours':2},
                  records=records, train_rows=train_end, chosen_neighbors=NEIGHBORS, validation_thresholds=cutoff)
    (RUN/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    torch.save(dict(neighbor_ids=ids.cpu(), neighbor_weights=weights.cpu(), feature_mean=mu.cpu(),
                    feature_std=std.cpu(), fits={k:(w.cpu(),b.cpu()) for k,(w,b) in parameter_sets.items()},
                    threshold=threshold.cpu()), RUN/'probe-state.pt')


if __name__ == '__main__':
    main()
