"""Atomic checkpoint files for restarting a training run at an epoch boundary."""

import hashlib
import json
import os
import random

import numpy as np
import torch


def run_identity(fields):
    environment = {"visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                   "torch": str(torch.__version__)}
    encoded = json.dumps([fields, environment], sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def capture_rng(device, loaders):
    name, keys, position, has_gauss, gaussian = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), position, has_gauss, gaussian),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
                loaders=[loader.generator.get_state() if loader.generator is not None else None
                         for loader in loaders])


def restore_rng(state, device, loaders):
    random.setstate(state["python"])
    name, keys, position, has_gauss, gaussian = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, gaussian))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)
    for loader, value in zip(loaders, state["loaders"], strict=True):
        if loader.generator is not None:
            loader.generator.set_state(value)


def read_state(path, identity):
    if not path.is_file():
        return None
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != 1 or state.get("identity") != identity:
        raise ValueError(f"Resume state does not match the frozen configuration or GPU: {path}")
    history = state["history"]
    if (len(history) != state["epoch"] + 1 or history[0]["event"] != "start"
            or any(row["event"] != "epoch" or row["epoch"] != number
                   for number, row in enumerate(history[1:], start=1))):
        raise ValueError(f"Resume state contains an incomplete epoch log: {path}")
    return state


def save_state(path, identity, history, **fields):
    temporary = path.with_suffix(".pt.partial")
    with temporary.open("wb") as output:
        torch.save(dict(version=1, identity=identity, history=history, **fields), output)
    publish_file(temporary, path)


def publish_file(temporary, path):
    with temporary.open("r+b") as source:
        os.fsync(source.fileno())
    temporary.replace(path)
    if os.name == "posix":
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def restore_log(path, history):
    temporary = path.with_suffix(".jsonl.partial")
    with temporary.open("w", encoding="utf-8") as output:
        for row in history:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=output)
    temporary.replace(path)
