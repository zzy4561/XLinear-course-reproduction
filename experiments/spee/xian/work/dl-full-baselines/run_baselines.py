"""Replay the external baselines rerun by the XLinear authors.

The authors did not publish their comparator recipes. This runner uses upstream
model implementations and released architectural settings, with the XLinear
dataset windows, split rules, training budget, and evaluation.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import random
import re
import shlex
import subprocess
import sys
import time
from itertools import islice
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader


HERE = Path(__file__).resolve().parent
WORK = HERE.parent
AUTHOR = WORK / "github-submit"
TSLIB = HERE / "Time-Series-Library"
RTSF = HERE / "RTSF"
PINNED = {
    TSLIB: "4e938a1767106324dd753b2a44832bf870a0252e",
    RTSF: "0fec00104f754f4fbf795b9b4da5fa2459b32e76",
}
sys.path.insert(0, str(WORK / "dl-full-training"))
from run_full import author_cases, data_path, finished_trial, trial_lock
sys.path[:0] = [str(HERE / "deps"), str(TSLIB)]

BENCHMARKS = ("electricity", "weather", "etth1", "etth2", "ettm1", "ettm2", "traffic")
REAL_WORLD = ("409215", "425012", "gtd_n", "gtd_s", "crop")
PEMS = ("pems03", "pems04", "pems07", "pems08")
PROFILE_MODELS = {
    "figure1": ("TimeXer", "TimeMixer", "iTransformer", "RLinear", "PatchTST", "Crossformer", "DLinear"),
    "figure4": ("TimeXer", "TimeMixer", "iTransformer", "RLinear", "PatchTST", "Crossformer", "TiDE", "DLinear"),
    "figure8": ("TimeXer", "TimeMixer", "iTransformer", "RLinear", "PatchTST", "TiDE", "DLinear"),
}
PLOT_MODELS = {
    "figure3": ("TimeXer", "TimeMixer", "iTransformer", "PatchTST", "DLinear"),
    "figure5": ("TimeXer", "PatchTST"),
}
ACCURACY_GROUPS = ("figure4-accuracy",)
MODELS = tuple(sorted({name for group in PROFILE_MODELS.values() for name in group} | {"TimesNet"}))
TRAIN_GROUPS = {
    "table2": ("table23", BENCHMARKS, ("TimeMixer",)),
    "table3": ("table23", REAL_WORLD, ("TimeXer", "iTransformer", "PatchTST")),
    "table5": ("table5", PEMS, ("TimeXer", "PatchTST")),
}
RECIPE_PROXY = {
    "409215": "etth1", "425012": "etth1", "crop": "etth1",
    "gtd_n": "weather", "gtd_s": "weather", **dict.fromkeys(PEMS, "traffic"),
}
MODEL_OPTIONS = {
    "activation", "channel_independence", "d_conv", "d_ff", "d_layers", "d_model",
    "decomp_method", "distil", "down_sampling_layers", "down_sampling_method",
    "down_sampling_window", "dropout", "e_layers", "expand", "factor", "individual",
    "moving_avg", "n_heads", "num_kernels", "patch_len", "seg_len", "top_k", "use_norm",
}


def read_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def default_options():
    defaults = {}
    code = ast.parse((TSLIB / "run.py").read_text(encoding="utf-8"))
    for node in ast.walk(code):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        name = ast.literal_eval(node.args[0]).removeprefix("--")
        for kw in node.keywords:
            if kw.arg == "default":
                defaults[name] = ast.literal_eval(kw.value)
    return defaults


def scripts(model, dataset, features):
    names = {"electricity": "ECL", "weather": "Weather", "traffic": "Traffic"}
    name = names.get(dataset, "ETT")
    suffix = "" if dataset in names else f"_{dataset[:3].upper()}{dataset[3:]}"
    if model == "TimeXer" and features == "MS":
        exogenous_dir = names.get(dataset, f"{dataset[:3].upper()}{dataset[3:]}")
        exogenous = TSLIB / "scripts/exogenous_forecast" / exogenous_dir / f"{model}.sh"
        if exogenous.is_file():
            return exogenous
    template = TSLIB / "scripts/long_term_forecast" / f"{name}_script" / f"{model}{suffix}.sh"
    if template.is_file():
        return template
    sibling = template.parent / f"{model}_ETTh2.sh"
    return sibling if name == "ETT" and sibling.is_file() else None


def settings_from_script(script, horizon, defaults):
    lines = script.read_text(encoding="utf-8").splitlines()
    variables = {}
    commands = []
    current = []
    for line in lines:
        line = line.strip()
        assignment = re.fullmatch(r"(\w+)=([^\r\n]+)", line)
        if assignment and not current:
            tokens = shlex.split(assignment[2], comments=True)
            if len(tokens) == 1:
                variables[assignment[1]] = tokens[0]
        if line.startswith("python") or current:
            current.append(line.rstrip("\\").strip())
            if not line.endswith("\\"):
                expanded = re.sub(r"\$(?:\{(\w+)\}|(\w+))", lambda match: variables.get(
                    match[1] or match[2], match[0]), " ".join(current))
                tokens = shlex.split(expanded, comments=True)
                values = {}
                for index, token in enumerate(tokens):
                    if not token.startswith("--"):
                        continue
                    key = token.removeprefix("--")
                    value = tokens[index + 1] if index + 1 < len(tokens) else "--"
                    values[key] = value if not value.startswith("--") else True
                commands.append(values)
                current.clear()
    if not commands:
        raise ValueError(f"No commands in upstream script: {script}")
    command = min(commands, key=lambda options: abs(int(options.get("pred_len", 96)) - horizon))
    chosen = {}
    for key in MODEL_OPTIONS & command.keys():
        raw = command[key]
        default = defaults.get(key)
        if key == "distil" and raw is True:
            chosen[key] = False
        elif isinstance(default, bool):
            chosen[key] = raw is True or str(raw).lower() in {"true", "1"}
        elif isinstance(default, (int, float)):
            chosen[key] = type(default)(raw)
        else:
            chosen[key] = raw
    return chosen, int(command.get("pred_len", 96))


def model_config(model, dataset, author_options, defaults, length, batch_size):
    features = author_options.features
    proxy = RECIPE_PROXY.get(dataset, dataset)
    script = scripts(model, proxy, features)
    if model == "RLinear":
        overrides = dict(channel=author_options.enc_in, rev=True,
                         drop=0.0 if dataset == "electricity" else 0.1)
        recipe = "RTSF/script.md (--rev, no --individual); Weather uses default dropout"
        recipe_horizon = 96
    elif script:
        overrides, recipe_horizon = settings_from_script(script, author_options.pred_len, defaults)
        recipe = script.relative_to(HERE).as_posix()
    else:
        overrides = {}
        recipe = "Time-Series-Library/run.py defaults; no matching released recipe"
        recipe_horizon = None
    data_options = {key: getattr(author_options, key) for key in (
        "seq_len", "label_len", "pred_len", "enc_in", "features", "data", "freq", "target",
        "train_epochs", "patience", "batch_size", "learning_rate", "lradj",
    )}
    config = dict(defaults)
    config.update(overrides, **data_options)
    config.update(task_name="long_term_forecast", model=model, dec_in=config["enc_in"],
                  c_out=config["enc_in"], seq_len=length or config["seq_len"],
                  batch_size=batch_size or config["batch_size"], embed="timeF")
    if model == "TimeXer" and config["seq_len"] % config["patch_len"]:
        raise ValueError("TimeXer patch length does not divide the input window")
    return SimpleNamespace(**config), recipe, recipe_horizon


def cases(args):
    group = args.group
    if group in TRAIN_GROUPS:
        author_group, datasets, models = TRAIN_GROUPS[group]
        length, batch, horizons = (None,), None, None
    elif group == "figure1":
        author_group, datasets, models = "table23", ("electricity",), PROFILE_MODELS[group]
        length, batch, horizons = (96,), 4, None
    elif group in ("figure4", "figure4-accuracy"):
        author_group, datasets, models = "table4", ("weather",), PROFILE_MODELS["figure4"]
        length, batch, horizons = (96,), 128, (96,)
    elif group == "figure8":
        author_group, datasets, models = "table4", ("weather",), PROFILE_MODELS[group]
        length, batch, horizons = (96, 192, 384, 768, 1536), 32, (96,)
    else:
        author_group, datasets = ("table4", ("electricity",)) if group == "figure3" else ("table5", ("pems03",))
        models = PLOT_MODELS[group]
        length, batch, horizons = (96,), None, (96,)
    for dataset, author_options, author_recipe in author_cases(AUTHOR, author_group):
        if dataset not in datasets or args.datasets and dataset not in args.datasets:
            continue
        if horizons and author_options.pred_len not in horizons or args.horizons and author_options.pred_len not in args.horizons:
            continue
        path = data_path(author_options, args.data_root, args.pems_root)
        for model in models:
            if args.models and model not in args.models:
                continue
            for lookback in length:
                if args.input_lengths and (lookback or author_options.seq_len) not in args.input_lengths:
                    continue
                yield dataset, model, lookback, batch, path, author_options, author_recipe


def build_model(model, config):
    if model == "RLinear":
        read_module("layers.Invertible", RTSF / "layers/Invertible.py")
        module = read_module("baseline_rlinear", RTSF / "models/RLinear.py")
    else:
        module = read_module(f"baseline_{model}", TSLIB / f"models/{model}.py")
    return module.Model(config)


def datasets_from(path, config, author_loader):
    classes = {
        "ETTh1": author_loader.Dataset_ETT_hour, "ETTh2": author_loader.Dataset_ETT_hour,
        "ETTm1": author_loader.Dataset_ETT_minute, "ETTm2": author_loader.Dataset_ETT_minute,
        "custom": author_loader.Dataset_Custom, "PEMS": author_loader.Dataset_PEMS,
    }
    return {
        split: classes[config.data](
            path.parent, flag=split, size=[config.seq_len, config.label_len, config.pred_len],
            features=config.features, data_path=path.name, target=config.target, timeenc=1, freq=config.freq,
        )
        for split in ("train", "val", "test")
    }


def forecast(model, batch, config, device):
    inputs, targets, *marks = (tensor.to(device=device, dtype=torch.float32) for tensor in batch)
    if config.data == "PEMS":
        x_mark, y_mark = None, None
    else:
        x_mark, y_mark = marks
    target = targets[:, -config.pred_len:, :]
    if config.model == "RLinear":
        predicted, _ = model(inputs, target)
    else:
        decoder = torch.cat((targets[:, :config.label_len, :], torch.zeros_like(target)), dim=1)
        # After PatchTST freezes BatchNorm, independent non-target series no
        # longer affect the MS forecast. Keep the original history and labels.
        model_inputs = inputs[..., -1:] if getattr(config, "patch_target_eval", False) and not model.training else inputs
        predicted = model(model_inputs, x_mark, decoder, y_mark)
    channels = slice(-1, None) if config.features == "MS" else slice(None)
    observed, predicted = target[..., channels], predicted[:, -config.pred_len:, channels]
    if predicted.shape != observed.shape:
        raise ValueError(f"{config.model}: prediction {predicted.shape} != target {observed.shape}")
    return predicted, observed, inputs


def microbatches(batch, limit):
    size = len(batch[0])
    if limit is None or limit >= size:
        yield batch, 1.0
        return
    for start in range(0, size, limit):
        part = tuple(value[start:start + limit] for value in batch)
        yield part, len(part[0]) / size


@torch.no_grad()
def validation(model, batches, config, device, limit):
    model.eval()
    losses = []
    for batch in batches:
        total = 0.0
        for part, weight in microbatches(batch, limit):
            predicted, observed, _ = forecast(model, part, config, device)
            total += weight * F.mse_loss(predicted.cpu(), observed.cpu()).item()
        losses.append(total)
    return float(np.mean(losses, dtype=np.float32))


@torch.no_grad()
def test(model, batches, config, device, metrics, example_indices, limit):
    model.eval()
    predicted_values, observed_values = [], []
    selected, history, forecasts, ground_truth = [], [], [], []
    squared, absolute, count, offset = 0.0, 0.0, 0, 0
    for batch in (part for whole in batches for part, _ in microbatches(whole, limit)):
        predicted, observed, inputs = forecast(model, batch, config, device)
        if config.features == "MS":
            predicted_values.append(predicted.cpu().numpy())
            observed_values.append(observed.cpu().numpy())
        else:
            errors = predicted - observed
            squared += errors.square().sum(dtype=torch.float64).item()
            absolute += errors.abs().sum(dtype=torch.float64).item()
            count += errors.numel()
        for index in example_indices:
            if offset <= index < offset + predicted.shape[0]:
                row = index - offset
                selected.append(index)
                history.append(inputs[row, :, -1].cpu().numpy())
                forecasts.append(predicted[row, :, -1].cpu().numpy())
                ground_truth.append(observed[row, :, -1].cpu().numpy())
        offset += predicted.shape[0]
    if config.features == "MS":
        preds, trues = np.concatenate(predicted_values), np.concatenate(observed_values)
        scores = {name: float(function(preds, trues)) for name, function in (
            ("mse", metrics.MSE), ("mae", metrics.MAE), ("nse", metrics.NSE),
            ("kge", metrics.KGE), ("mape", metrics.MAPE),
        )}
    else:
        scores = {"mse": squared / count, "mae": absolute / count}
    examples = dict(test_indices=selected, history=history, predictions=forecasts, targets=ground_truth)
    return {f"test_{key}": value if math.isfinite(value) else None for key, value in scores.items()}, examples, offset


def training_step(model, optimizer, batch, config, device, limit=None):
    optimizer.zero_grad(set_to_none=True)
    total = None
    for part, weight in microbatches(batch, limit):
        predicted, observed, _ = forecast(model, part, config, device)
        loss = weight * F.mse_loss(predicted, observed)
        loss.backward()
        total = loss.detach() if total is None else total + loss.detach()
    optimizer.step()
    return total


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def profile(model, optimizer, train, config, device, args):
    if len(train) < args.warmup + args.profile_steps:
        raise ValueError("The profiling iteration budget exceeds one training epoch")
    batches = iter(train)
    model.train()
    for batch in islice(batches, args.warmup):
        training_step(model, optimizer, batch, config, device)
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    for batch in islice(batches, args.profile_steps):
        training_step(model, optimizer, batch, config, device)
    synchronize(device)
    elapsed = time.perf_counter() - started
    return dict(
        training_ms_per_iter=elapsed * 1000 / args.profile_steps,
        peak_allocated_gb=torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None,
        peak_reserved_gb=torch.cuda.max_memory_reserved(device) / 1e9 if device.type == "cuda" else None,
        performance_scope="FP32 H2D and training step including DataLoader iteration; no validation",
    )


def train_case(model, optimizer, scheduler, loaders, config, device, args, metrics, tools, record, compact=None):
    train, val, testing = (loaders[key] for key in ("train", "val", "test"))
    replay = None
    if compact is not None:
        from fast_execution import ReplayedTraining
        replay = ReplayedTraining(model, optimizer, config, device, compact["train"], training_step)
    checkpoint, best_val, best_epoch, stale, steps = None, math.inf, None, 0, 0
    training_seconds = 0.0
    started = time.perf_counter()
    cap = min(config.train_epochs, args.max_epochs or config.train_epochs)
    for epoch in range(1, cap + 1):
        model.train()
        epoch_start = time.perf_counter()
        if replay is None:
            losses = []
            next_progress = epoch_start + 60
            total_batches = min(len(train), args.max_train_batches or len(train))
            for batch_index, batch in enumerate(islice(train, args.max_train_batches), start=1):
                losses.append(training_step(model, optimizer, batch, config, device, args.microbatch_size))
                if time.perf_counter() >= next_progress:
                    synchronize(device)
                    now = time.perf_counter()
                    record(event="train_progress", epoch=epoch, epoch_batches_completed=batch_index,
                           epoch_batches_total=total_batches, epoch_train_seconds=now - epoch_start)
                    next_progress = now + 60
            losses = torch.stack(losses)
        else:
            losses = replay.epoch(train, args.max_train_batches)
        train_mse = losses.mean().item()
        training_seconds += time.perf_counter() - epoch_start
        steps += len(losses)
        validation_batches = (islice(val, args.max_eval_batches) if compact is None
                              else compact["val"].batches(val, args.max_eval_batches, device))
        val_mse = validation(model, validation_batches, config, device, args.microbatch_size)
        # The authors also created a test-loader iterator after each validation.
        # Its RNG draw is retained without repeatedly scoring the held-out test split.
        iter(testing)
        if not math.isfinite(train_mse) or not math.isfinite(val_mse):
            raise RuntimeError(f"Non-finite training/validation loss at epoch {epoch}")
        if val_mse <= best_val:
            best_val, best_epoch, stale = val_mse, epoch, 0
            checkpoint = {name: value.detach().to("cpu", copy=True) for name, value in model.state_dict().items()}
        else:
            stale += 1
        record(event="epoch", epoch=epoch, train_mse=train_mse, val_mse=val_mse, updates=steps,
               learning_rate=float(optimizer.param_groups[0]["lr"]))
        if stale >= config.patience:
            break
        tools.adjust_learning_rate(optimizer, scheduler, epoch, config, printout=False)
        if replay is not None:
            replay.apply_epoch_learning_rate()
    if replay is not None:
        replay.close(steps)
    model.load_state_dict(checkpoint)
    test_batches = (islice(testing, args.max_eval_batches) if compact is None
                    else compact["test"].batches(testing, args.max_eval_batches, device))
    scores, examples, tested = test(model, test_batches, config, device, metrics, args.prediction_indices,
                                    args.microbatch_size)
    if args.prediction_indices and sorted(examples["test_indices"]) != sorted(set(args.prediction_indices)):
        raise ValueError(f"One or more requested example indices are outside {tested} test windows")
    return dict(**scores, test_windows=tested, epochs=epoch, best_epoch=best_epoch, best_val_mse=best_val,
                updates=steps, seconds=time.perf_counter() - started, training_seconds=training_seconds), examples


def run_case(job, args, defaults, author_loader, metrics, tools, device):
    dataset, model_name, length, batch, path, author_options, author_recipe = job
    patch_token_chunk = getattr(args, "patch_token_chunk", None)
    config, model_recipe, recipe_horizon = model_config(
        model_name, dataset, author_options, defaults, length, args.batch_size or batch)
    config.root_path, config.data_path = str(path.parent.resolve()), path.name
    patch_target_eval = bool(getattr(args, "patch_target_eval", False) and model_name == "PatchTST"
                             and config.features == "MS")
    patch_target_train_stats = getattr(args, "patch_target_train_stats", False)
    if patch_target_train_stats and config.features != "MS":
        raise ValueError("Chunked target statistics are only available for MS PatchTST")
    profile_case = args.group in PROFILE_MODELS
    tag = f"{args.group}-{model_name}-{dataset}-l{config.seq_len}-h{config.pred_len}-s{args.seed}"
    out = args.output / f"{tag}.jsonl"
    with path.open("rb") as source:
        data_sha256 = hashlib.file_digest(source, "sha256").hexdigest()
    metadata = dict(
        group=args.group, model=model_name, dataset=dataset, seq_len=config.seq_len, horizon=config.pred_len,
        features=config.features, device=str(device), seed=args.seed, torch_version=torch.__version__,
        reconstruction=True, author_recipe=author_recipe, architecture_recipe=model_recipe,
        architecture_recipe_horizon=recipe_horizon, repo_commit=PINNED[RTSF if model_name == "RLinear" else TSLIB],
        data_file=str(path.resolve()), data_sha256=data_sha256, effective_config=vars(config).copy(),
        calendar_marks=config.data != "PEMS",
        smoke=bool(args.max_train_batches or args.max_eval_batches or args.max_epochs
                   or profile_case and (args.profile_steps < 100 or args.warmup < 10)),
        limits=[args.max_epochs, args.max_train_batches, args.max_eval_batches],
        microbatch_size=args.microbatch_size,
        profile_warmup=args.warmup if profile_case else None,
        profile_iterations=args.profile_steps if profile_case else None,
        prediction_indices=args.prediction_indices,
    )
    with trial_lock(out):
        # Execution metadata stays outside the matching keys so a completed eager
        # run is reusable when the same modeling recipe requests graph replay.
        expected = metadata.copy()
        if not args.prediction_indices:
            expected.pop("prediction_indices")
        if finished_trial(out, expected):
            if args.prediction_indices and not out.with_suffix(".predictions.npz").is_file():
                raise FileNotFoundError(f"Completed run is missing its requested prediction arrays: {out}")
            return
        execution = dict(
            implementation="compact-cuda-graph-v1" if args.cuda_graph else "eager",
            cuda_graph=args.cuda_graph, optimizer_variant="fused-capturable" if args.cuda_graph else "default",
            hardware=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        )
        if patch_token_chunk:
            execution.update(
                implementation="patchtst-checkpointed-series-v1", patch_token_chunk=patch_token_chunk,
                terminal_batchnorm="full_batch_all_series", checkpoint_preserves_rng=True,
                dropout_order_can_differ_from_full_tensor=True,
                decoded_channels="target_after_global_normalization" if config.features == "MS" else "all",
            )
        if patch_target_eval:
            execution["evaluation_path"] = "target_series_only_frozen_batchnorm"
            config.patch_target_eval = True
        if patch_target_train_stats:
            execution["terminal_batchnorm"] = "all_series_pooled_chunk_stats_target_output"
        with out.open("x", encoding="utf-8") as stream:
            def record(**fields):
                print(json.dumps({**metadata, **execution, **fields}, allow_nan=False), file=stream, flush=True)
            record(event="start")
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            model = build_model(model_name, config).float().to(device)
            if patch_target_eval:
                norms = [module for module in model.modules() if isinstance(module, torch.nn.BatchNorm1d)]
                if (len(norms) != 1 or norms[0] is not model.encoder.norm[1]
                        or not norms[0].track_running_stats):
                    raise ValueError("PatchTST target-only evaluation requires the frozen terminal BatchNorm")
            if patch_token_chunk:
                from patch_token_chunk import ChunkedPatchTST
                model = ChunkedPatchTST(model, patch_token_chunk, target_only=config.features == "MS",
                                        target_train_stats=patch_target_train_stats)
            needed_splits = datasets_from(path, config, author_loader)
            compact = None
            if args.cuda_graph:
                from fast_execution import CompactWindows
                compact = {key: CompactWindows(value, config, device) for key, value in needed_splits.items()}
                del needed_splits
                loaders = {key: value.loader(config, key != "test") for key, value in compact.items()}
                optimizer = torch.optim.Adam(
                    model.parameters(), lr=torch.tensor(config.learning_rate, device=device),
                    fused=True, capturable=True,
                )
            else:
                loaders = {key: DataLoader(value, batch_size=config.batch_size, shuffle=key != "test", drop_last=True)
                           for key, value in needed_splits.items()}
                optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
            scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer, max_lr=config.learning_rate, steps_per_epoch=len(loaders["train"]),
                pct_start=0.3, epochs=config.train_epochs,
            )
            if args.cuda_graph:
                record(event="optimizer", initial_learning_rate=float(optimizer.param_groups[0]["lr"]),
                       adam_betas=list(optimizer.param_groups[0]["betas"]), batches_per_epoch=len(loaders["train"]))
            if profile_case:
                scores, examples = profile(model, optimizer, loaders["train"], config, device, args), {}
            else:
                scores, examples = train_case(model, optimizer, scheduler, loaders, config, device, args,
                                              metrics, tools, record, compact)
            if examples and examples["test_indices"]:
                np.savez_compressed(args.output / f"{tag}.predictions.npz", **examples)
            record(event="result", params=sum(p.numel() for p in model.parameters()), **scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=tuple(TRAIN_GROUPS) + tuple(PROFILE_MODELS) + tuple(PLOT_MODELS)
                        + ACCURACY_GROUPS,
                        required=True)
    parser.add_argument("--datasets", nargs="+", type=str.lower)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--horizons", nargs="+", type=int)
    parser.add_argument("--input-lengths", nargs="+", type=int)
    parser.add_argument("--data-root", type=Path, default=WORK / "dl12-data/dataset")
    parser.add_argument("--pems-root", type=Path, default=WORK / "dl-full-data/PEMS")
    parser.add_argument("--output", type=Path, default=WORK / "dl-full-results/externals")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--prediction-indices", nargs="+", default=[], type=int)
    parser.add_argument("--profile-steps", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--max-train-batches", type=int)
    parser.add_argument("--max-eval-batches", type=int)
    parser.add_argument("--max-epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--microbatch-size", type=int, help="Accumulate within each configured batch before updating")
    parser.add_argument("--patch-token-chunk", type=int,
                        help="Checkpoint chunks of PatchTST series while retaining full-batch normalization")
    parser.add_argument("--patch-target-eval", action="store_true",
                        help="Use only the endogenous series in MS PatchTST evaluation after freezing BatchNorm")
    parser.add_argument("--patch-target-train-stats", action="store_true",
                        help="Merge global training BatchNorm statistics by chunk and normalize only the MS target")
    parser.add_argument("--cuda-graph", action="store_true", help="Train with compact batches and CUDA graph replay")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if args.profile_steps < 1 or args.warmup < 1 or any(
            n is not None and n < 1 for n in (args.max_train_batches, args.max_eval_batches, args.max_epochs,
                                               args.batch_size, args.microbatch_size, args.patch_token_chunk,
                                               args.cpu_threads)):
        parser.error("window, limit and batch counts must be positive")
    if args.microbatch_size and args.group in PROFILE_MODELS:
        parser.error("profiling compares whole training batches; microbatching is disabled")
    if args.cuda_graph and (args.device != "cuda" or args.group in PROFILE_MODELS or args.microbatch_size):
        parser.error("--cuda-graph requires CUDA training without microbatching; timing profiles use eager execution")
    if args.patch_token_chunk and (args.models != ["PatchTST"] or args.cuda_graph or args.microbatch_size
                                   or args.group in PROFILE_MODELS):
        parser.error("--patch-token-chunk requires --models PatchTST and eager full-batch training")
    if args.patch_target_train_stats and not args.patch_token_chunk:
        parser.error("--patch-target-train-stats requires --patch-token-chunk")
    if args.patch_target_eval and args.group in PROFILE_MODELS:
        parser.error("timing profiles have no validation phase")
    if any(index < 0 for index in args.prediction_indices):
        parser.error("test indices are zero-based and must be nonnegative")
    for repo in (TSLIB, RTSF):
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if head != PINNED[repo]:
            raise RuntimeError(f"{repo.name}: checkout {head} differs from pinned {PINNED[repo]}")
    jobs = list(cases(args))
    if not jobs:
        parser.error("no matching cases")
    defaults = default_options()
    if args.plan:
        for dataset, model, length, batch, path, author_options, _ in jobs:
            config, recipe, recipe_horizon = model_config(model, dataset, author_options, defaults,
                                                          length, args.batch_size or batch)
            print(f"{dataset}\t{model}\t{config.features}\t{config.seq_len}\t{config.pred_len}\t"
                  f"{config.batch_size}\t{path.is_file()}\t{recipe}\t{recipe_horizon}")
        return
    torch.set_num_threads(args.cpu_threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available")
    torch.backends.cuda.matmul.allow_tf32 = False
    author_loader = read_module("xlinear_data_loader", AUTHOR / "data_provider/data_loader.py")
    author_loader.time_features = read_module("xlinear_timefeatures", AUTHOR / "utils/timefeatures.py").time_features
    metrics = read_module("xlinear_metrics", AUTHOR / "utils/metrics.py")
    tools = read_module("xlinear_tools", AUTHOR / "utils/tools.py")
    args.output.mkdir(parents=True, exist_ok=True)
    failures = []
    for job in jobs:
        try:
            run_case(job, args, defaults, author_loader, metrics, tools, device)
        except Exception as exc:
            if not args.continue_on_error:
                raise
            dataset, model, length, _, _, options, _ = job
            failing = (str(device), args.group, dataset, model, length or options.seq_len, options.pred_len, repr(exc))
            failures.append(failing)
            with (args.output / "failures.jsonl").open("a", encoding="utf-8") as failure_log:
                print(json.dumps(failing), file=failure_log)
            if device.type == "cuda" and isinstance(exc, torch.cuda.OutOfMemoryError):
                torch.cuda.empty_cache()
    if failures:
        raise SystemExit(f"{len(failures)} case(s) failed. See {args.output / 'failures.jsonl'}")


if __name__ == "__main__":
    main()
