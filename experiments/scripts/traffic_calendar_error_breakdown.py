import json

import torch

from traffic_calendar_diagnostic import RUN, L, base, load_inputs, templates, windows
from run_traffic_calendar_eval import CalendarResidual, make_variant


@torch.inference_mode()
def diagnose():
    torch.backends.cuda.matmul.allow_tf32 = False
    values, phases, bounds = load_inputs()
    train = values[:bounds['train'][1]]
    high_cut = torch.quantile(train, 0.95, dim=0)
    table = templates(values, phases, len(train))['week_median']
    residual_cut = torch.quantile(train - table[phases[:len(train)]], 0.95, dim=0)
    old, _ = make_variant(2025, 'full')
    new, _ = make_variant(2025, 'calendar')
    old = base.TiledFoldedXLinear(old, 256)
    new = CalendarResidual(base.TiledFoldedXLinear(new, 256), table)
    group_names = ('up_to_train_p95', 'above_train_p95', 'up_to_train_positive_residual_p95',
                   'above_train_positive_residual_p95')
    report = {}
    for split in ('val', 'test'):
        a,b = bounds[split]
        data = windows(values, {split:(a,b)})[split]
        clock = phases[a:b].unfold(0, L + base.HORIZON, 1)
        totals = torch.zeros(len(group_names), 7, device='cuda', dtype=torch.float64)
        for raw, timestamps in zip(data.split(base.BATCH), clock.split(base.BATCH)):
            x, y = raw[:, :L].contiguous(), raw[:, L:]
            old_error, new_error = old(x) - y, new(x, timestamps) - y
            highest = y > high_cut
            unusual = y - table[timestamps[:, L:]] > residual_cut
            for j, mask in enumerate((~highest, highest, ~unusual, unusual)):
                totals[j, 0] += mask.sum()
                for k, err in enumerate((old_error, new_error)):
                    totals[j, 1 + k * 3] += (err.square()*mask).sum(dtype=torch.float64)
                    totals[j, 2 + k * 3] += (err.abs()*mask).sum(dtype=torch.float64)
                    totals[j, 3 + k * 3] += (err*mask).sum(dtype=torch.float64)
        metrics = {}
        for name, row in zip(group_names, totals.tolist()):
            n, os, oa, ob, ns, na, nb = row
            metrics[name] = dict(count=int(n), fraction=n/data[:, L:].numel(),
                                 full=dict(mse=os/n, mae=oa/n, mean_signed_error=ob/n),
                                 calendar=dict(mse=ns/n, mae=na/n, mean_signed_error=nb/n),
                                 contribution_to_mse_gap=(ns-os)/data[:, L:].numel())
        report[split] = metrics
    (RUN/'error-breakdown.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    diagnose()
