import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
import torch

from traffic_calendar_diagnostic import WORK, L, H, base, load_inputs, windows

RUN = WORK / 'traffic-peak-transport'
RADIUS = 3
BLOCK = 24
DAYS = H // BLOCK
SEED = 2025
RIDGE = .002


def component(prediction, threshold):
    excess = (prediction - threshold).clamp_min(0)
    shifts = excess.unfold(1, 2*RADIUS+1, 1)
    return excess, shifts


def lead_slice(day):
    return slice(max(day*BLOCK,RADIUS)-RADIUS,min((day+1)*BLOCK,H-RADIUS)-RADIUS)


def correction(prediction, threshold, coefficients):
    excess, shifts = component(prediction, threshold)
    result = prediction.clone()
    for day in range(DAYS):
        s = lead_slice(day)
        h = slice(s.start+RADIUS,s.stop+RADIUS)
        result[:,h].sub_(excess[:,h]).add_(shifts[:,s] @ coefficients[day])
    return result


@torch.inference_mode()
def fit(forecasts, targets, threshold):
    support = RADIUS*2+1
    gram = torch.zeros((DAYS,support,support),device='cuda',dtype=torch.float64)
    rhs = torch.zeros((DAYS,support),device='cuda',dtype=torch.float64)
    sizes = [0]*DAYS
    for p,y in zip(forecasts.split(base.BATCH), targets.split(base.BATCH)):
        excess, shifts = component(p, threshold)
        for j in range(DAYS):
            s = lead_slice(j)
            h = slice(s.start+RADIUS,s.stop+RADIUS)
            x = shifts[:,s].reshape(-1,support).contiguous()
            response = (y[:,h]-p[:,h]+excess[:,h]).reshape(-1)
            gram[j].add_(x.T @ x)
            rhs[j].add_(x.T @ response)
            sizes[j] += len(x)
    amplitude = np.zeros((DAYS,support))
    both = np.zeros_like(amplitude)
    identity = np.eye(support)[RADIUS]
    for day in range(DAYS):
        matrix = gram[day].cpu().numpy()/sizes[day] + RIDGE*np.eye(support)
        linear = rhs[day].cpu().numpy()/sizes[day] + RIDGE*identity
        amplitude[day,RADIUS] = np.clip(linear[RADIUS]/matrix[RADIUS,RADIUS],0,2)
        result = minimize(lambda x: x@matrix@x - 2*linear@x, identity,
                          jac=lambda x: 2*(matrix@x-linear), method='SLSQP',
                          bounds=[(0,2)]*support, constraints=[dict(type='ineq',fun=lambda x:2-x.sum(),
                                                                    jac=lambda x:-np.ones_like(x))],
                          options=dict(ftol=1e-12,maxiter=200))
        assert result.success and result.x.sum() <= 2.000001, result.message
        both[day] = result.x
    return {name:torch.as_tensor(value,device='cuda',dtype=torch.float32)
            for name,value in [('amplitude_only',amplitude),('local_mass_and_shift',both)]}


@torch.inference_mode()
def evaluate(p_all, y_all, threshold, high_threshold, fitted, oracle=False):
    names = ['original',*fitted]
    totals = torch.zeros(3, 4, device='cuda',dtype=torch.float64)
    high_n = torch.zeros((),device='cuda',dtype=torch.int64)
    upper_bound = torch.zeros(3,device='cuda',dtype=torch.float64)
    peak_num = torch.zeros((),device='cuda',dtype=torch.int64)
    peak_diff = torch.zeros(2,device='cuda',dtype=torch.float64)
    for p,y in zip(p_all.split(base.BATCH), y_all.split(base.BATCH)):
        high = y > high_threshold
        high_n.add_(high.sum())
        for j,z in enumerate([p,*[correction(p,threshold,w) for w in fitted.values()]]):
            error = z-y
            sq, ab = error.square(), error.abs()
            totals[j,0].add_(sq.sum(dtype=torch.float64))
            totals[j,1].add_(ab.sum(dtype=torch.float64))
            totals[j,2].add_((sq*high).sum(dtype=torch.float64))
            totals[j,3].add_((sq*~high).sum(dtype=torch.float64))
        if oracle:
            excess, shifts = component(p,threshold)
            for day in range(DAYS):
                s = lead_slice(day)
                h = slice(s.start+RADIUS,s.stop+RADIUS)
                day_y, day_p = y[:,h],p[:,h]
                target_max, target_peak = day_y.max(dim=1)
                pred_max, pred_peak = day_p.max(dim=1)
                peak = target_max > high_threshold
                base_e = excess[:,h]
                target_e = day_y-day_p+base_e
                initial = (base_e-target_e).square().sum(dim=1)
                shifted = (shifts[:,s]-target_e[...,None]).square().sum(dim=1).amin(dim=-1)
                scale = ((base_e*target_e).sum(dim=1)/base_e.square().sum(dim=1).clamp_min(1e-8)).clamp(0,2)
                amplitude = (base_e*scale[:,None,:]-target_e).square().sum(dim=1)
                peak_diff[0].add_(((pred_peak-target_peak).abs()*peak).sum())
                peak_diff[1].add_(((pred_max-target_max)*peak).sum(dtype=torch.float64))
                for k, x in enumerate((initial,shifted,amplitude)):
                    upper_bound[k].add_((x*peak).sum(dtype=torch.float64))
                peak_num.add_(peak.sum())
    n = y_all.numel()
    nh = int(high_n.item())
    report = {name:dict(mse=s/n,mae=a/n,high_mse=sh/nh,ordinary_mse=so/(n-nh))
              for name,(s,a,sh,so) in zip(names,totals.tolist())}
    aux = None
    if oracle:
        initial,bestshift,bestamp = upper_bound.tolist()
        days = int(peak_num.item())
        aux = dict(truly_high_sensor_days=days,peak_time_mae_hours=peak_diff[0].item()/days,
                   peak_signed_error=peak_diff[1].item()/days,
                   favorable_local_shift_oracle_percent=100*(1-bestshift/initial),
                   favorable_amplitude_oracle_percent=100*(1-bestamp/initial),
                   note='Oracle uses realized outcomes to choose one shift/gain per sensor-day; it diagnoses potential under this intervention and cannot forecast.')
    return dict(points=n,high_points=nh,metrics=report,oracle=aux)


@torch.inference_mode()
def predict(net, inputs):
    return torch.cat([net(batch.contiguous()) for batch in inputs.split(base.BATCH)])


def advances(m, orig):
    return m['mse'] <= .995*orig['mse'] and m['mae'] <= orig['mae']+.001


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    data, _, bounds = load_inputs()
    p90, p95 = torch.quantile(data[:bounds['train'][1]],torch.tensor([.9,.95],device='cuda'),dim=0)
    w = windows(data, bounds)
    net = base.make_model(SEED).eval()
    state = torch.load(WORK/'traffic-main-innovation'/'seed-2025.pt',weights_only=True,map_location='cpu')
    net.load_state_dict(state['model'])
    optimized = base.TiledFoldedXLinear(net,256)
    raw = w['val']
    actual = raw[:,L:]
    val_prediction = predict(optimized,raw[:,:L])
    pivot = len(raw)*2//3
    held_start = pivot+H-1
    assert (pivot-1)+H <= held_start
    fitted = fit(val_prediction[:pivot],actual[:pivot],p90)
    held = evaluate(val_prediction[held_start:],actual[held_start:],p90,p95,fitted,oracle=True)
    print(json.dumps({'validation':held,'coefficients':{k:v.tolist() for k,v in fitted.items()}},allow_nan=False),flush=True)
    passed = [key for key in fitted if advances(held['metrics'][key],held['metrics']['original'])]
    benchmark = {}
    for batch in (1,16):
        model = base.FoldedXLinear(net) if batch==1 else optimized
        sample = raw[held_start::23][:batch,:L].contiguous()
        benchmark[str(batch)] = base.benchmark({'baseline':model,
                     'shift_and_gain':lambda x: correction(model(x),p90,fitted['local_mass_and_shift'])},sample,41)

    report = dict(seed=SEED,metric='forecast MSE/MAE',device=torch.cuda.get_device_name(),
                  precision='FP32 TF32 off',firings_quantile=.9,eval_high_quantile=.95,shifts=list(range(-3,4)),
                  validation_fit_windows=pivot,validation_holdout_windows=len(raw)-held_start,
                  validation_holdout=held,weights={k:v.tolist() for k,v in fitted.items()},
                  validation_gate_passed=passed,timing=benchmark)
    if passed:
        test_model = predict(optimized,w['test'][:,:L])
        report['exploratory_test'] = evaluate(test_model,w['test'][:,L:],p90,p95,fitted)
    (RUN/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print('Timing',json.dumps(benchmark),'Advanced',passed,flush=True)
    if passed:
        print('Exploratory test',json.dumps(report['exploratory_test']),flush=True)


if __name__ == '__main__':
    main()
