import argparse
import json
from pathlib import Path
import sys

import torch

from fold_xlinear_inference import FoldedXLinear, TiledFoldedXLinear
from traffic_gate_pilot import make_model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--full-checkpoint', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from data_provider.data_loader import Dataset_Custom
    from models import XLinear

    report = json.loads(args.report.read_text(encoding='utf8'))
    data = Dataset_Custom(args.data.resolve().parent, flag='test', size=[96, 48, 96], features='M',
                          data_path=args.data.name, timeenc=1, freq='h')
    extra = {}
    for width, hidden, checkpoint in ((128, 64, args.checkpoint), (2048, 400, args.full_checkpoint)):
        profile = report['comparisons'][str(width)]['strict_fp32']
        windows = sorted({profile[m]['worst_output']['window'] for m in ('split', 'tiled')})
        model = make_model(XLinear, 'dense', None, width, hidden).eval()
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
        model = model.cuda().double().eval()
        variants = {'split': FoldedXLinear(model, 'fold_split_matmul'),
                    'tiled': TiledFoldedXLinear(model, 32 if width == 128 else 256)}
        outputs = {}
        for i in windows:
            # Hold the actual FP32 model input fixed, casting only its representation
            # and the checkpoint coefficients to FP64 for the second calculation.
            x = torch.tensor(data.data_x[i:i + 96], dtype=torch.float32, device='cuda').double().unsqueeze(0)
            expected = model(x)
            outputs[str(i)] = {name: float((variant(x) - expected).abs().max())
                               for name, variant in variants.items()}
            assert max(outputs[str(i)].values()) < 1e-10, outputs
        extra[str(width)] = outputs
    report['fp64_on_windows_with_largest_fp32_output_delta'] = extra
    args.report.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps(extra), flush=True)


if __name__ == '__main__':
    main()
