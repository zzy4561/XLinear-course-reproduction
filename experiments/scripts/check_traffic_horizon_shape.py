import json
import sys
from pathlib import Path

import torch
from torch import nn

work = Path(__file__).resolve().parent
sys.path.insert(0, str(work / 'XLinear-course-reproduction' / 'project'))
from traffic_inference import benchmark, make_model, read_splits
from fold_xlinear_inference import FoldedXLinear, TiledFoldedXLinear


@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32 = False
    samples = read_splits(work / 'traffic-tslib.download')['test'][0][::113][:16].contiguous()
    model = make_model(2025).eval()
    checkpoint = torch.load(work / 'traffic-main-innovation' / 'seed-2025.pt',
                            map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['model'])
    trained_weight = model.head[-1].weight.detach()
    trained_bias = model.head[-1].bias.detach()
    results = {}
    for horizon in (96, 336, 720):
        if horizon != 96:
            rows = torch.arange(horizon, device='cuda') % trained_weight.shape[0]
            head = nn.Linear(trained_weight.shape[1], horizon, device='cuda').eval()
            head.weight.copy_(trained_weight[rows])
            head.bias.copy_(trained_bias[rows])
            model.head[-1] = head
            model.pred_len = horizon
        methods = {'original': model, 'split': FoldedXLinear(model),
                   'tiled256': TiledFoldedXLinear(model, 256)}
        accuracy = {}
        for mode, dtype in [('FP32', torch.float32), ('FP16', torch.float16), ('BF16', torch.bfloat16)]:
            with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
                reference = model(samples)
                assert reference.shape == (16, horizon, 862)
                comparisons = {}
                for name in ('split', 'tiled256'):
                    result = methods[name](samples)
                    delta = (result.float() - reference).abs().flatten()
                    comparisons[name] = dict(output_dtype=str(result.dtype), p99_abs=delta.quantile(.99).item(),
                                             max_abs=delta.max().item(), nonfinite=(~result.isfinite()).sum().item())
                accuracy[mode] = comparisons
        timing = {batch: benchmark(methods, samples[:batch], repeats=21) for batch in (1, 16)}
        results[horizon] = dict(error=accuracy, fp32_benchmark=timing)
        print(horizon, json.dumps(results[horizon]), flush=True)
    payload = dict(protocol='Traffic seed 2025 checkpoint. Keep the trained 96-step backbone and extend the head by cyclically repeating the learned 96 head rows. This is an output-shape stress test, not a forecast accuracy evaluation for 336 or 720.',
                   seed=2025, windows=16, traffic_channels=862, history_steps=96, tf32=False,
                   gpu=torch.cuda.get_device_name(), torch_version=torch.__version__, results=results)
    (work / 'traffic-horizon-shape-probe.json').write_text(json.dumps(payload, indent=2), encoding='utf-8')


if __name__ == '__main__':
    run()
