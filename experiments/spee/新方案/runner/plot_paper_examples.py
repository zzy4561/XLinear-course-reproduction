"""Render Figure 3/5 test traces and Figure 6 DE gate activations on CPU."""

import argparse
from collections import defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import BadZipFile

PACKAGE = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(PACKAGE / "reports/.matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARCHIVE = PACKAGE.parent / "xian/work"
WINDOWS = ARCHIVE / "dl-full-data/figure-windows"
DE_INDEX = 1680
FIGURES = {
    3: ("electricity", "M", (0,), ("iTransformer", "TimeXer", "TimeMixer", "PatchTST", "DLinear", "XLinear")),
    5: ("pems03", "MS", (4160, 2240), ("XLinear", "TimeXer", "PatchTST")),
}
COLORS = {"original": "#31678a", "spee": "#197859", None: "#813f63"}


def path_text(path):
    return path.relative_to(PACKAGE.parent).as_posix() if path.is_relative_to(PACKAGE.parent) else str(path)


def completed_logs(roots, seed):
    for path in sorted({path.resolve() for root in roots for path in root.rglob("*.jsonl")}):
        if {"acceptance", "smoke", "smokes"} & {item.casefold() for item in path.parts[:-1]}:
            continue
        try:
            lines = path.read_bytes().splitlines()
            first, last = json.loads(lines[0]), json.loads(lines[-1])
        except (ValueError, OSError, IndexError):
            continue
        if not isinstance(first, dict) or not isinstance(last, dict):
            continue
        keys = ("dataset", "model", "seed", "features", "method")
        if (first.get("event") != "start" or last.get("event") != "result"
                or first.get("smoke") or last.get("smoke") or last.get("seed") != seed
                or any(first.get(key) != last.get(key) for key in keys)
                or (first.get("max_epochs") or 0) < (first.get("author_max_epochs") or 0)):
            continue
        if str(last.get("dataset", "")).lower() not in ("electricity", "pems03", "de"):
            continue
        row = {**first, **last}
        row.update(dataset=row["dataset"].lower(), log=path,
                   batch_size=row.get("batch_size", row.get("effective_config", {}).get("batch_size")),
                   lookback=row.get("input_length", row.get("seq_len")))
        yield row


def artifact(row, suffix):
    return row["log"].with_suffix(suffix)


def prediction_arrays(row):
    path = artifact(row, ".predictions.npz")
    with np.load(path, allow_pickle=False) as source:
        arrays = {name: source[name] for name in ("test_indices", "history", "targets", "predictions")}
    indices = arrays["test_indices"]
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or np.any(indices < 0) or np.any(indices[1:] <= indices[:-1])):
        raise ValueError("test indices must be sorted, unique, nonnegative integers")
    requested = row.get("prediction_indices")
    if requested and list(indices) != sorted(set(requested)):
        raise ValueError("saved indices differ from the run request")
    for name, width in (("history", row["lookback"]), ("targets", row["horizon"]),
                        ("predictions", row["horizon"])):
        if arrays[name].shape != (len(indices), width) or not np.isfinite(arrays[name]).all():
            raise ValueError(f"invalid {name} array")
    return {int(index): {name: arrays[name][i] for name in ("history", "targets", "predictions")}
            for i, index in enumerate(indices)}


def digitized_curves(csv_path):
    curves = defaultdict(list)
    if not csv_path.is_file():
        return {}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (int(row["figure"]), row["model"], int(row["test_index"]))
            curves[key].append((int(row["time_step"]), float(row["standardized_ground_truth"]),
                                float(row["digitized_paper_forecast"])))
    return {
        key: np.asarray(sorted(values))[:, 1:]
        for key, values in curves.items()
        if [value[0] for value in sorted(values)] == list(range(96, 192)) and np.isfinite(values).all()
    }


def newer(row):
    log = row["log"]
    return (log.is_relative_to(PACKAGE), row.get("protocol") != "controlled", log.stat().st_mtime_ns)


def forecast_panel(rows, figure, models, windows, paper):
    traces, rejected, absent = {}, [], []
    observed = {}
    for row in sorted(rows, key=newer, reverse=True):
        model, method, batch = row["model"], row.get("method"), row.get("batch_size")
        if model == "XLinear" and method not in ("original", "spee"):
            continue
        if model not in models or not artifact(row, ".predictions.npz").is_file():
            continue
        try:
            samples = prediction_arrays(row)
            selected = []
            for index in windows:
                if index not in samples:
                    continue
                reference = paper.get((figure, model, index))
                sample = samples[index]
                if reference is not None and not np.allclose(sample["targets"], reference[:, 0], rtol=0, atol=5e-5):
                    raise ValueError(f"target values do not match the paper's selected window {index}")
                if index in observed and any(not np.allclose(sample[field], observed[index][field], rtol=0, atol=5e-5)
                                             for field in ("history", "targets")):
                    raise ValueError(f"observations do not agree with the accepted case for window {index}")
                selected.append((index, sample))
            for index, sample in selected:
                key = (model, method, batch if model == "XLinear" else None, index)
                traces.setdefault(key, (row, sample))
                observed.setdefault(index, sample)
        except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
            rejected.append({"log": path_text(row["log"]), "reason": str(error)})
    for index in windows:
        for model in models:
            methods = ("original", "spee") if model == "XLinear" else (None,)
            for method in methods:
                if not any(key[:2] == (model, method) and key[-1] == index for key in traces):
                    absent.append({"model": model, "method": method, "test_index": index})
    return traces, absent, rejected


def draw_forecasts(figure, rows, paper, output):
    dataset, mode, indices, models = FIGURES[figure]
    rows = [row for row in rows if row["dataset"] == dataset and row["features"] == mode
            and (row["lookback"], row["horizon"]) == (96, 96)]
    traces, absent, rejected = forecast_panel(rows, figure, models, indices, paper)
    available = [{"model": key[0], "method": key[1], "batch_size": row.get("batch_size"), "test_index": key[-1],
                  "source": path_text(artifact(row, ".predictions.npz"))}
                 for key, (row, _) in traces.items()]
    outcome = dict(status="complete" if not absent else "partial" if available else "awaiting_saved_predictions",
                   dataset=dataset, mode=mode, test_indices=indices, measured=available, missing=absent,
                   rejected=rejected,
                   digitized_reference_panels=sum((figure, model, index) in paper for model in models for index in indices))
    if not available:
        return outcome
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), layout="constrained")
    panels = [(index, model) for index in indices for model in models]
    for axis, (index, model) in zip(axes.flat, panels, strict=True):
        panel = [(key, sample) for key, (_, sample) in traces.items() if key[0] == model and key[-1] == index]
        observed = next((sample for key, (_, sample) in traces.items() if key[-1] == index), None)
        if observed is not None:
            axis.plot(np.r_[observed["history"], observed["targets"]], color="#283747", lw=1.1, label="Observed")
        if (reference := paper.get((figure, model, index))) is not None:
            axis.plot(range(96, 192), reference[:, 1], color="#a66f37", ls=":", lw=1.4, label="Paper trace (approx.)")
        for (_, method, batch, _), sample in panel:
            label = ("SPEE" if method == "spee" else "XLinear") + f" B{batch}" if method else "Local replay"
            axis.plot(range(96, 192), sample["predictions"], color=COLORS[method],
                      ls="--" if batch == 4 else "-", lw=1.25, label=label)
        axis.axvline(95, color="#9dabb8", lw=0.7)
        axis.set_title(f"{model} • test window {index}" + (" • local pending" if not panel else ""))
        axis.set_xlim(0, 191)
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            axis.legend(handles, labels, fontsize=7, loc="best")
    fig.supxlabel("Time step (96 observed + 96 forecast)")
    fig.supylabel("Training-standardized target")
    fig.suptitle(f"Figure {figure}  |  {dataset.upper()} {mode}  |  saved predictions and digitized reference")
    name = f"figure{figure}-forecasts.png"
    fig.savefig(output / name, dpi=175)
    plt.close(fig)
    return {**outcome, "figure": name}


def de_activations(row, data, index):
    import torch
    from data_provider.data_loader import Dataset_Custom
    from models.XLinear import Model

    checkpoint_path = artifact(row, ".checkpoint.pt")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if any(checkpoint.get(field) != row.get(field) for field in ("method", "activation", "seed", "best_epoch")):
        raise ValueError("checkpoint identity does not match the completed run")
    config = SimpleNamespace(**checkpoint["config"])
    if (config.features, config.seq_len, config.pred_len, config.enc_in, config.target) != ("MS", 168, 24, 3, "OT"):
        raise ValueError("checkpoint is not for the three-variable DE MS 168→24 experiment")
    if getattr(config, "spee_mode", checkpoint["method"]) != checkpoint["method"]:
        raise ValueError("checkpoint configuration and method disagree")
    config.spee_mode = checkpoint["method"]
    with data.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row.get("data_sha256"):
            raise ValueError("DE file hash does not match the completed run")
    model = Model(config).eval()
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    dataset = Dataset_Custom(
        data.parent, flag="test", size=[config.seq_len, config.label_len, config.pred_len],
        features=config.features, data_path=data.name, target=config.target,
        timeenc=int(config.embed == "timeF"), freq=config.freq,
    )
    observed = dataset[index][0].astype(np.float32)
    saved = prediction_arrays(row)[index]
    np.testing.assert_allclose(observed[:, -1], saved["history"], rtol=0, atol=5e-6)
    captures = {}

    def save(name):
        def receive(_module, _inputs, output):
            captures[name] = output[0].detach().numpy().copy()
        return receive

    tgm, vgm = model.backbone.temproal.weight[-1], model.backbone.cross.weight[-1]
    if not isinstance(tgm, torch.nn.Sigmoid) or not isinstance(vgm, torch.nn.Sigmoid):
        raise ValueError("Figure 6 requires the final sigmoid of both gates")
    with torch.inference_mode(), tgm.register_forward_hook(save("tgm")), vgm.register_forward_hook(save("vgm")):
        predicted = model(torch.from_numpy(observed[None]))[0, :, -1].numpy()
    np.testing.assert_allclose(predicted, saved["predictions"], rtol=2e-4, atol=1e-4)
    for key, size in (("tgm", (1, config.d_model * 2)), ("vgm", (config.d_model, 3))):
        weights = captures[key]
        if weights.shape != size or not np.isfinite(weights).all() or np.any((weights < 0) | (weights > 1)):
            raise ValueError(f"invalid {key} sigmoid activations")
    return observed, captures


def draw_de(rows, data, output):
    import torch
    torch.set_num_threads(2)
    sys.path.insert(0, str(PACKAGE / "repository"))
    accepted, rejected = {}, []
    for row in sorted(rows, key=newer, reverse=True):
        method = row.get("method")
        if (row["dataset"] != "de" or row["features"] != "MS" or row["model"] != "XLinear"
                or (row["lookback"], row["horizon"]) != (168, 24) or row.get("activation") != "sigmoid"
                or method not in ("original", "spee") or method in accepted):
            continue
        if not all(artifact(row, suffix).is_file() for suffix in (".checkpoint.pt", ".predictions.npz")):
            rejected.append({"log": path_text(row["log"]), "reason": "missing checkpoint or saved DE predictions"})
            continue
        try:
            history, weights = de_activations(row, data, DE_INDEX)
            accepted[method] = (row, history, weights)
        except (OSError, ValueError, KeyError, AttributeError, AssertionError, TypeError, RuntimeError, BadZipFile) as error:
            rejected.append({"log": path_text(row["log"]), "reason": str(error)})
    missing = [method for method in ("original", "spee") if method not in accepted]
    outcome = dict(status="complete" if not missing else "partial" if accepted else "awaiting_checkpoints",
                   test_index=DE_INDEX, sources=[{"method": method, "checkpoint": path_text(artifact(row, ".checkpoint.pt")),
                                                 "predictions": path_text(artifact(row, ".predictions.npz"))}
                                                for method, (row, _, _) in accepted.items()],
                   missing=missing, rejected=rejected,
                   comparison="Selected historical DE input window; published model weights are unavailable.")
    if not accepted:
        return outcome
    fig = plt.figure(figsize=(5 + 3.8 * len(accepted), 5.5), layout="constrained")
    outer = fig.add_gridspec(1, len(accepted) + 1, width_ratios=[1.1, *([1] * len(accepted))])
    histories = outer[0].subgridspec(3, 1)
    history = next(iter(accepted.values()))[1]
    for i, label in enumerate(("Wind power", "Amprion zonal load", "Electricity price")):
        axis = fig.add_subplot(histories[i])
        axis.plot(history[:, i], color="#31678a")
        axis.set_ylabel(label, fontsize=9)
        axis.set_xlim(0, len(history) - 1)
        axis.tick_params(labelbottom=i == 2)
    axis.set_xlabel("Hour within test window")
    heatmaps = []
    for i, (method, (_, observed, weights)) in enumerate(sorted(accepted.items()), start=1):
        np.testing.assert_array_equal(history, observed)
        grid = outer[i].subgridspec(2, 1, height_ratios=[1, 3])
        tgm, vgm = (fig.add_subplot(grid[j]) for j in range(2))
        heatmaps.extend((tgm, vgm))
        heatmap = tgm.imshow(weights["tgm"], aspect="auto", vmin=0, vmax=1)
        vgm.imshow(weights["vgm"], aspect="auto", vmin=0, vmax=1)
        title = "SPEE" if method == "spee" else "XLinear"
        tgm.set_title(f"{title} TGM")
        tgm.set_yticks([])
        tgm.set_xlabel("Latent gate feature")
        vgm.set_title(f"{title} VGM")
        vgm.set_xticks(range(3), ["Wind", "Load", "Target token"])
        vgm.set_ylabel("Latent feature")
    fig.colorbar(heatmap, ax=heatmaps, label="Sigmoid output", shrink=0.8)
    fig.suptitle(f"Figure 6  |  DE test window {DE_INDEX}  |  local checkpoints")
    name = "figure6-de-gates.png"
    fig.savefig(output / name, dpi=175)
    plt.close(fig)
    return {**outcome, "figure": name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs="+", type=Path,
                        default=[PACKAGE / "results", ARCHIVE / "dl-full-results"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paper-traces", type=Path, default=WINDOWS / "published_curve_traces.csv")
    parser.add_argument("--de-data", type=Path, default=ARCHIVE / "dl12-data/dataset/EPF/DE.csv")
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()
    output = args.output.resolve()
    if output == PACKAGE or not output.is_relative_to(PACKAGE):
        parser.error("--output must be a subdirectory of 新方案")
    output.mkdir(parents=True, exist_ok=True)
    rows = list(completed_logs(args.logs, args.seed))
    paper = digitized_curves(args.paper_traces)
    status = {str(figure): draw_forecasts(figure, rows, paper, output) for figure in FIGURES}
    status["6"] = draw_de(rows, args.de_data, output)
    status["paper_trace_source"] = path_text(args.paper_traces.resolve()) if paper else None
    result = json.dumps(status, ensure_ascii=False, indent=2)
    (output / "paper-example-status.json").write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
