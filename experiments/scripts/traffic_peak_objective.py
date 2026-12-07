import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from traffic_calendar_diagnostic import DATA, WORK, L, H, base, load_inputs, windows
from traffic_peak_transport import evaluate, predict, advances

RUN = WORK / 'traffic-peak-objective'
SEED = 2025
PENALTY = .10
EPOCHS = 3
BLOCK = 24


def train_objective(prediction, target):
    mse = F.mse_loss(prediction, target)
    p = prediction.reshape(len(prediction),H//BLOCK,BLOCK,-1)
    y = target.reshape_as(p)
    peak_p = p.topk(2,dim=2).values.float().mean(dim=2)
    peak_y = y.topk(2,dim=2).values.float().mean(dim=2)
    return mse + PENALTY*F.mse_loss(peak_p, peak_y)


@torch.inference_mode()
def snapshot(model, data, cutoff):
    estimate = predict(model,data[:,:L])
    y = data[:,L:]
    report = evaluate(estimate,y,cutoff,cutoff,{},oracle=False)['metrics']['original']
    p_day = estimate.reshape(len(y),H//24,24,-1)
    y_day = y.reshape_as(p_day)
    p_peaks = p_day.topk(2,dim=2).values.mean(dim=2)
    y_peaks = y_day.topk(2,dim=2).values.mean(dim=2)
    peak_mae = (p_peaks-y_peaks).abs().mean(dtype=torch.float64).item()
    return dict(**report,daily_top_two_mae=peak_mae)


def main():
    train_log = RUN / 'training.jsonl'
    state_path = RUN / 'candidate.pt'
    if train_log.is_file():
        raise FileExistsError(f'Existing trial: {train_log}')
    data, _, bounds = load_inputs()
    split = {name:(w[:,:L],w[:,L:]) for name,w in windows(data,{k:v for k,v in bounds.items() if k!='test'}).items()}
    model = base.make_model(SEED)
    with train_log.open('x',encoding='utf-8') as file:
        def log(fields):
            if fields.get('event') == 'epoch':
                fields['train_objective'] = fields.pop('train_mse')
            line = json.dumps(fields,allow_nan=False)
            print(line,file=file,flush=True)
            print(line,flush=True)
        log(dict(event='start',seed=SEED,coefficient=PENALTY,epochs=EPOCHS,
                 data_sha256=base.TRAFFIC_SHA256,width=2048,batch=base.BATCH,
                 device=torch.cuda.get_device_name(),pytorch=str(torch.__version__)))
        saved_namespace = base.F
        try:
            base.F = SimpleNamespace(mse_loss=train_objective)
            base.train_model(model,split,SEED,EPOCHS,state_path,log)
        finally:
            base.F = saved_namespace

    torch.backends.cuda.matmul.allow_tf32 = False
    cutoff = torch.quantile(data[:bounds['train'][1]],.95,dim=0)
    original_path = WORK/'traffic-main-innovation'/'seed-2025.pt'
    cases = {}
    full = windows(data,bounds)
    for name,path in [('baseline',original_path),('peak_loss',state_path)]:
        ckpt = torch.load(path,weights_only=True,map_location='cpu')
        model.load_state_dict(ckpt['model'])
        folded = base.TiledFoldedXLinear(model.eval(),256)
        cases[name] = dict(val=snapshot(folded,full['val'],cutoff),epoch=ckpt['epoch'],
                           state_hash=hashlib.sha256(path.read_bytes()).hexdigest())
        print(name,json.dumps(cases[name]),flush=True)
    passed = advances(cases['peak_loss']['val'],cases['baseline']['val'])
    if passed:
        for name,path in [('baseline',original_path),('peak_loss',state_path)]:
            model.load_state_dict(torch.load(path,weights_only=True,map_location='cpu')['model'])
            cases[name]['test'] = snapshot(base.TiledFoldedXLinear(model.eval(),256),full['test'],cutoff)
    result = dict(seed=SEED,coefficient=PENALTY,epochs=EPOCHS,validation_gate_passed=passed,
                  comparisons=cases,precision='FP32 TF32 off',
                  evaluation_scope='existing Traffic protocol; test if used is retrospective')
    (RUN/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')
    print('Result',json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
