import hashlib
import json
import sys
from pathlib import Path

import torch

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK / 'XLinear-course-reproduction' / 'project'))
import traffic_inference as base

SEED = 2028
EPOCHS = 3
HORIZON = 336
TEMPORAL_WIDTH = 336
VARIABLE_WIDTH = 48
DATA = WORK / 'traffic-tslib.download'
RUN = WORK / 'traffic-336-seed-2028'
CHECKPOINT = RUN / 'seed-2028.pt'
base.HORIZON = HORIZON


def make_model():
    base.random.seed(SEED)
    base.np.random.seed(SEED)
    torch.manual_seed(SEED)
    config = base.SimpleNamespace(seq_len=base.HISTORY, pred_len=HORIZON, d_model=base.WIDTH,
                                  enc_in=base.CHANNELS, c_ff=VARIABLE_WIDTH, t_ff=TEMPORAL_WIDTH,
                                  usenorm=1, embed_dropout=0.3, head_dropout=0.7,
                                  t_dropout=0.3, c_dropout=0.1, features='M')
    return base.XLinear.Model(config).cuda()


def train():
    RUN.mkdir(exist_ok=True)
    log_path = RUN / 'seed-2028.jsonl'
    if log_path.exists():
        raise FileExistsError(f'Experiment log already exists: {log_path}')
    splits = base.read_splits(DATA)
    protocol = dict(seed=SEED, epochs=EPOCHS, training_batch=base.BATCH, horizon=HORIZON,
                    history=base.HISTORY, channels=base.CHANNELS, model_width=base.WIDTH,
                    temporal_width=TEMPORAL_WIDTH, variable_width=VARIABLE_WIDTH,
                    t_dropout=0.3, c_dropout=0.1, head_dropout=0.7, embed_dropout=0.3,
                    dataset_sha256=base.TRAFFIC_SHA256, lr=1e-4, optimizer='fused Adam',
                    training_precision='BF16 CUDA autocast with FP32 parameters',
                    best_checkpoint='minimum validation MSE',
                    split_windows={name: len(split[0]) for name, split in splits.items()},
                    gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                    cuda=torch.version.cuda)
    (RUN / 'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    with log_path.open('x', encoding='utf-8') as log_file:
        def log(fields):
            line = json.dumps(fields, allow_nan=False)
            print(line, file=log_file, flush=True)
            print(line, flush=True)

        log(dict(event='start', **protocol))
        base.train_model(make_model(), splits, SEED, EPOCHS, CHECKPOINT, log)
        digest = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
        log(dict(event='checkpoint_identity', sha256=digest))


if __name__ == '__main__':
    train()
