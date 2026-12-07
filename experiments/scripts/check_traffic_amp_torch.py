import json
import sys
from pathlib import Path
from statistics import mean

import torch

work = Path(__file__).resolve().parent
sys.path.insert(0, str(work / 'XLinear-course-reproduction' / 'project'))
from array import array
import hashlib
from types import SimpleNamespace
sys.path.insert(0, str(work / 'XLinear-course-reproduction'))
from models import XLinear


def make_model(seed):
    return XLinear.Model(SimpleNamespace(
        seq_len=96, pred_len=96, d_model=2048, enc_in=862, c_ff=64, t_ff=400,
        usenorm=1, embed_dropout=0.1, head_dropout=0.7, t_dropout=0.1,
        c_dropout=0.1, features='M')).cuda()


def read_splits(path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == 'cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16'
    data = array('d')
    with path.open() as source:
        header = next(source).strip().split(',')
        assert header[0] == 'date' and header[-1] == 'OT'
        for line in source:
            data.extend(map(float, line.strip().split(',')[1:]))
    values = torch.frombuffer(data, dtype=torch.float64).reshape(-1, 862).cuda()
    training = values[:int(len(values) * 0.7)]
    scale, mean = torch.std_mean(training, dim=0, correction=0)
    scale[scale == 0] = 1
    test = ((values[-(int(len(values) * 0.2) + 96):] - mean) / scale).float()
    windows = test.unfold(0, 192, 1).transpose(1, 2)
    assert len(windows) == 3413
    return {'test': (windows[:, :96], windows[:, 96:])}
from fold_xlinear_inference import FoldedXLinear, TiledFoldedXLinear


class FP32FinishSplit(FoldedXLinear):
    def finish(self, prediction, mean, scale):
        prediction = prediction.transpose(1, 2).float()
        return prediction.mul_(scale).add_(mean)


def metrics(estimate, reference, target):
    dtype = str(estimate.dtype).replace('torch.', '')
    estimate, reference, target = estimate.float(), reference.float(), target.float()
    residual = estimate - target
    delta = (estimate - reference).abs().flatten()
    reference_residual = reference - target
    mse = residual.square().mean(dtype=torch.float64).item()
    mae = residual.abs().mean(dtype=torch.float64).item()
    reference_mse = reference_residual.square().mean(dtype=torch.float64).item()
    reference_mae = reference_residual.abs().mean(dtype=torch.float64).item()
    return dict(dtype=dtype, count=delta.numel(),
                mean_abs=delta.mean(dtype=torch.float64).item(), p99_abs=delta.quantile(0.99).item(),
                max_abs=delta.max().item(), nonfinite=(~estimate.isfinite()).sum().item(),
                mse=mse, mae=mae, mse_delta=mse-reference_mse, mae_delta=mae-reference_mae)


@torch.inference_mode()
def run():
    seed = 2025
    torch.backends.cuda.matmul.allow_tf32 = False
    x, target = read_splits(work / 'traffic-tslib.download')['test']
    indices = torch.linspace(0, len(x) - 1, 96, device='cuda').round().long()
    x, target = x[indices].contiguous(), target[indices].contiguous()
    model = make_model(seed).eval()
    path = work / 'traffic-main-innovation' / f'seed-{seed}.pt'
    checkpoint = torch.load(path, weights_only=True, map_location='cpu')
    model.load_state_dict(checkpoint['model'])
    methods = {'original': model, 'split': FoldedXLinear(model),
               'split_finish_fp32': FP32FinishSplit(model),
               'tiled256': TiledFoldedXLinear(model, 256)}
    results = {}
    for label, dtype in [('fp32', torch.float32), ('fp16', torch.float16), ('bf16', torch.bfloat16)]:
        estimates = {}
        for name, method in methods.items():
            with torch.autocast('cuda', enabled=label != 'fp32', dtype=dtype):
                estimates[name] = torch.cat([method(batch) for batch in x.split(16)])
        results[label] = {name: metrics(prediction, estimates['original'], target) for name, prediction in estimates.items()}
        if label == 'fp32':
            fp32_reference = estimates['original']
        else:
            results[label]['original_vs_original_fp32'] = metrics(estimates['original'], fp32_reference, target)
        print(label, json.dumps(results[label]), flush=True)
    payload = dict(seed=seed, windows=len(indices), indices=indices.tolist(), batch=16,
                   gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                   tf32=False, results=results)
    (work / 'traffic-amp-diagnostic-torch.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    run()

