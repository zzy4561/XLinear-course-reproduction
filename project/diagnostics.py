"""Reproduction sensitivity checks around the upstream ETTh1 MS configuration."""

import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_provider import data_factory
from data_provider.data_loader import Dataset_ETT_hour
from models.XLinear import Model


def settings(dataset):
    return {
        "random_seed": 2025,
        "is_training": 1,
        "root_path": "./dataset/",
        "data_path": f"{dataset}.csv",
        "model": "XLinear",
        "data": dataset,
        "features": "MS",
        "seq_len": 96,
        "pred_len": 96,
        "enc_in": 7,
        "d_model": 512 if dataset == "ETTh1" else 256,
        "t_ff": 128 if dataset == "ETTh1" else 64,
        "c_ff": 7,
        "t_dropout": 0,
        "c_dropout": 0,
        "head_dropout": 0.2 if dataset == "ETTh1" else 0.4,
        "embed_dropout": 0,
        "patience": 5 if dataset == "ETTh1" else 3,
        "des": "Exp",
        "train_epochs": 30,
        "batch_size": 32,
        "itr": 1,
        "learning_rate": 0.0001,
        "num_workers": 0,
    }


class TrainQuantileClippedETT(Dataset_ETT_hour):
    """Clip only history values with bounds fitted on the upstream train period."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        train_kwargs = dict(kwargs, flag="train")
        train = self if kwargs["flag"] == "train" else Dataset_ETT_hour(**train_kwargs)
        lower, upper = np.quantile(train.data_x, [0.01, 0.99], axis=0)
        self.data_x = np.clip(self.data_x, lower, upper)


def train(condition, epochs):
    dataset = "ETTh2" if condition == "etth2" else "ETTh1"
    args = settings(dataset)
    args["model_id"] = f"{dataset}_96_96_rq_{condition}"
    changes = {
        "lr": {"learning_rate": 0.0002},
        "short": {"train_epochs": epochs or 10},
    }
    args.update(changes.get(condition, {}))
    if condition == "short" and epochs is not None:
        args["model_id"] += str(epochs)

    if condition == "clip":
        data_factory.data_dict[dataset] = TrainQuantileClippedETT
    flags = ["--use_amp"] if condition == "amp" else []
    argv = [token for key, value in args.items() for token in (f"--{key}", str(value))]
    sys.argv = ["run_longExp.py", *argv, *flags]
    print(f"Command: {sys.executable} {' '.join(sys.argv)}", flush=True)
    if condition == "clip":
        print("Data override: clip input only at training channel-wise 1%-99% quantiles.", flush=True)
    runpy.run_path(str(ROOT / "run_longExp.py"), run_name="__main__")


def evaluate(checkpoint, dataset_name):
    config = SimpleNamespace(**settings(dataset_name), usenorm=1)
    dataset = Dataset_ETT_hour(
        root_path=config.root_path,
        data_path=config.data_path,
        flag="test",
        size=[config.seq_len, 48, config.pred_len],
        features=config.features,
        target="OT",
        timeenc=1,
    )
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Model(config).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    model.eval()
    errors = {"xlinear": [], "persistence": [], "seasonal_24h": []}
    targets = []
    with torch.inference_mode():
        for x, y, _, _ in DataLoader(dataset, batch_size=config.batch_size):
            x = x.to(device, dtype=torch.float32)
            target = y[:, -config.pred_len :, -1:].numpy().astype(np.float32)
            original = model(x).cpu().numpy()
            previous = x[:, -1:, -1:].cpu().numpy()
            seasonal = x[:, -24:, -1:].cpu().numpy()
            seasonal = np.tile(seasonal, (1, (config.pred_len + 23) // 24, 1))
            errors["xlinear"].append(original - target)
            errors["persistence"].append(previous - target)
            errors["seasonal_24h"].append(seasonal[:, : config.pred_len, :] - target)
            targets.append(target)

    target = np.concatenate(targets).astype(np.float64)
    original_windows = len(dataset) // config.batch_size * config.batch_size
    for name, chunks in errors.items():
        error = np.concatenate(chunks).astype(np.float64)
        for scope, count in [("upstream", original_windows), ("full", len(dataset))]:
            squared = np.square(error[:count])
            mse = squared.mean()
            print(json.dumps({
                "dataset": dataset_name,
                "method": name,
                "scope": scope,
                "windows": count,
                "mse": mse,
                "mae": np.abs(error[:count]).mean(),
                "rmse": np.sqrt(mse),
                "nse": 1 - mse / target[:count].var(),
            }), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["clip", "lr", "short", "amp", "etth2", "eval"])
    parser.add_argument("--epochs", type=int, help="Epoch cap for short (default: 10)")
    parser.add_argument("--checkpoint", type=Path, help="Existing upstream checkpoint for eval")
    parser.add_argument("--dataset", choices=["ETTh1", "ETTh2"], default="ETTh1", help="Dataset for eval")
    args = parser.parse_args()
    if args.condition == "eval":
        if args.checkpoint is None:
            parser.error("eval requires --checkpoint")
        checkpoint = args.checkpoint.resolve(strict=True)
    if args.condition == "amp" and not torch.cuda.is_available():
        parser.error("amp requires a CUDA-enabled PyTorch environment")
    if args.epochs is not None and (args.condition != "short" or args.epochs < 1):
        parser.error("--epochs requires short and a positive epoch cap")
    os.chdir(ROOT)
    print(f"PyTorch={torch.__version__}; CUDA={torch.version.cuda}; condition={args.condition}", flush=True)
    if args.condition == "eval":
        evaluate(checkpoint, args.dataset)
    else:
        train(args.condition, args.epochs)


if __name__ == "__main__":
    main()
