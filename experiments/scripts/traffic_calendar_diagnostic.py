import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

WORK = Path(__file__).resolve().parent
RUN = WORK / 'traffic-calendar'
sys.path.insert(0, str(WORK / 'XLinear-course-reproduction' / 'project'))
import traffic_inference as base

DATA = WORK / 'traffic-tslib.download'
WEEK = 168
L, H = base.HISTORY, base.HORIZON


def load_inputs():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == base.TRAFFIC_SHA256
    df = pd.read_csv(DATA)
    dates = pd.to_datetime(df.pop('date'))
    cols = [c for c in df if c != 'OT'] + ['OT']
    values = df[cols].to_numpy()
    ntrain, ntest = int(len(df) * .7), int(len(df) * .2)
    nval = len(df) - ntrain - ntest
    values = StandardScaler().fit(values[:ntrain]).transform(values)
    y = torch.as_tensor(values, device='cuda', dtype=torch.float32)
    phase = torch.as_tensor((dates.dt.dayofweek * 24 + dates.dt.hour).to_numpy(), device='cuda', dtype=torch.long)
    assert y.shape[1] == 862 and torch.isfinite(y).all() and dates.is_monotonic_increasing
    bounds = {'train': (0, ntrain), 'val': (ntrain-L, ntrain+nval), 'test': (ntrain+nval-L, len(df))}
    return y, phase, bounds


def windows(rows, bounds):
    return {key: rows[a:b].unfold(0, L + H, 1).transpose(1, 2)
            for key, (a, b) in bounds.items()}


def templates(values, phase, end):
    grouped = [values[:end][phase[:end] == h] for h in range(WEEK)]
    assert all(len(g) > 50 for g in grouped)
    mean = torch.stack([g.mean(dim=0) for g in grouped])
    median = torch.stack([g.median(dim=0).values for g in grouped])
    return {'week_mean': mean, 'week_median': median}


def scores(predictions, target):
    result = {}
    for name, y in predictions.items():
        r = y - target
        result[name] = dict(mse=r.square().mean(dtype=torch.float64).item(),
                            mae=r.abs().mean(dtype=torch.float64).item())
    return result


@torch.inference_mode()
def diagnose():
    values, phase, bounds = load_inputs()
    train_end = bounds['train'][1]
    phase = phase[:bounds['val'][1]]
    bounds = {key: value for key, value in bounds.items() if key != 'test'}
    x = windows(values, bounds)['val']
    observed = x[:, L:].contiguous()
    calendar = {name: windows(table[phase], bounds)['val'][:, L:].contiguous()
                for name, table in templates(values, phase, train_end).items()}
    estimate = {}
    torch.backends.cuda.matmul.allow_tf32 = False
    model = base.make_model(2025).eval()
    weights = torch.load(WORK / 'traffic-main-innovation' / 'seed-2025.pt', weights_only=True, map_location='cpu')
    model.load_state_dict(weights['model'])
    optimized = base.TiledFoldedXLinear(model, 256)
    with torch.inference_mode():
        anchor = torch.cat([optimized(z[:, :L].contiguous()) for z in x.split(base.BATCH)])
    cut = 2 * len(x) // 3
    held_out = cut + H - 1
    assert cut - 1 + H <= held_out
    fit, evaluation = slice(0, cut), slice(held_out, len(x))
    prediction_sets = {'xlinear': anchor[evaluation]}
    calendar_scores = {}
    for key, prediction in calendar.items():
        delta = prediction[fit] - anchor[fit]
        optimal = (((observed[fit] - anchor[fit]) * delta).sum(dtype=torch.float64)
                   / delta.square().sum(dtype=torch.float64)).clamp(0, 1).item()
        calendar_scores[key] = optimal
        prediction_sets[key] = prediction[evaluation]
        prediction_sets[key + '_blend'] = torch.lerp(anchor[evaluation], prediction[evaluation], optimal)
    out = dict(validation_total=len(x), fit_windows=cut, final_validation_windows=len(x)-held_out,
               xlinear_all=scores({'xlinear': anchor}, observed)['xlinear'],
               full_validation_calendar=scores(calendar, observed),
               blend_weights=calendar_scores, final_validation=scores(prediction_sets, observed[evaluation]))
    (RUN / 'diagnostic.json').write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    diagnose()
