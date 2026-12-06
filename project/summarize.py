"""Summarize completed runs and generate the figures used in the reports."""

import argparse
import json
from pathlib import Path
import re
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PAPER = {
    "ETTh1": {"mse": 0.055, "mae": 0.178},
    "ETTh2": {"mse": 0.130, "mae": 0.277},
}
METRICS = ("mse", "mae")
METHODS = ("original", "tied", "narrow", "dlinear", "seasonal")
GATE_METHODS = METHODS[:3]
NAMES = {
    "original": "XLinear", "tied": "Tied gate", "narrow": "Half width",
    "dlinear": "DLinear (OT)", "seasonal": "Seasonal naive",
}
COLORS = {
    "original": "#244983", "tied": "#06766E", "narrow": "#BE640F",
    "dlinear": "#674787", "seasonal": "#667482",
}
NUMBER = r"([0-9.eE+-]+)"
OFFICIAL_METRICS = re.compile(r"^mse:" + NUMBER + r", mae:" + NUMBER, re.M)
OFFICIAL_EPOCH = re.compile(
    r"^Epoch: (\d+), Steps: (\d+) \| Train Loss: " + NUMBER
    + r" Vali Loss: " + NUMBER + r" Test Loss: " + NUMBER, re.M,
)
OFFICIAL_TIME = re.compile(r"^Epoch: \d+ cost time: " + NUMBER, re.M)


def describe(values):
    values = [value for value in values if value is not None]
    if not values:
        return {"n": 0, "mean": None, "sample_sd": None}
    return {
        "n": len(values), "mean": mean(values),
        "sample_sd": stdev(values) if len(values) > 1 else None,
    }


def stats(runs, keys):
    return {key: describe([run.get(key) for run in runs]) for key in keys}


def complete_text(path):
    # A concurrently written log can end with an unfinished record.
    return path.read_text(encoding="utf-8-sig", errors="replace").rpartition("\n")[0]


def read_official(path, dataset, device, seed):
    body = complete_text(path)
    result = OFFICIAL_METRICS.search(body)
    if result is None:
        return None
    history = [
        {"epoch": int(epoch), "steps": int(steps), "train_mse": float(train),
         "val_mse": float(val), "test_mse": float(test)}
        for epoch, steps, train, val, test in OFFICIAL_EPOCH.findall(body)
    ]
    if seed is None:
        seed = int(re.search(r"--random_seed (\d+)", body).group(1))
    mse, mae = map(float, result.groups())
    return {
        "dataset": dataset, "device": device, "seed": seed, "log": path.name,
        "mse": mse, "mae": mae, "epochs": len(history),
        "best_epoch": min(history, key=lambda row: (row["val_mse"], -row["epoch"]))["epoch"],
        "epoch_seconds_sum": sum(map(float, OFFICIAL_TIME.findall(body))),
        "history": history,
    }


def official_runs(logs):
    runs = {dataset: [] for dataset in PAPER}
    pilots = []
    for path in sorted(logs.glob("official-*.log")):
        if match := re.fullmatch(r"official-(ETTh[12])-(\d+)-(cuda|cpu)\.log", path.name):
            dataset, seed, device = match.groups()
            if run := read_official(path, dataset, device, int(seed)):
                runs[dataset].append(run)
        elif match := re.fullmatch(r"official-(ETTh[12])-(cuda|cpu)-smoke\.log", path.name):
            dataset, device = match.groups()
            if run := read_official(path, dataset, device, None):
                pilots.append(run)
    return runs, pilots


def controlled_runs(logs):
    for path in sorted((logs / "controlled").glob("*.jsonl")):
        records = [json.loads(line) for line in complete_text(path).splitlines() if line.strip()]
        if records and "test_mse" in records[-1]:
            result = records[-1]
            result["log"] = f"controlled/{path.name}"
            result["history"] = records[:-1]
            result["epochs"] = len(records) - 1
            result["mse"] = result["test_mse"]
            result["mae"] = result["test_mae"]
            yield result


def run_without_history(run):
    return {key: value for key, value in run.items() if key != "history"}


def pair_effects(baseline, variant):
    originals = {run["seed"]: run for run in baseline}
    pairs = []
    for run in variant:
        if run["seed"] not in originals:
            continue
        original = originals[run["seed"]]
        pair = {"seed": run["seed"]}
        for key in (*METRICS, "params", "seconds"):
            pair[f"{key}_delta"] = run[key] - original[key]
            pair[f"{key}_relative_pct"] = 100 * pair[f"{key}_delta"] / original[key]
        pairs.append(pair)
    fields = [f"{key}_{suffix}" for key in (*METRICS, "params", "seconds")
              for suffix in ("delta", "relative_pct")]
    return {"runs": pairs, "stats": stats(pairs, fields)}


def finish(fig, figures, stem):
    fig.savefig(figures / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def reproduction_figure(runs, pilots, figures, device):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2), layout="constrained")
    for ax, metric in zip(axes, METRICS):
        for index, (dataset, paper) in enumerate(PAPER.items()):
            ax.scatter(index - .10, paper[metric], marker="s", color="#202D41",
                       label="Paper" if index == 0 else None, zorder=3)
            samples = [run for run in runs[dataset] if run["device"] == device]
            estimate = describe([run[metric] for run in samples])
            if samples:
                ax.errorbar(index + .10, estimate["mean"], yerr=estimate["sample_sd"], fmt="o",
                            color=COLORS["tied"], capsize=4, zorder=3)
                ax.annotate(f"n={len(samples)}", (index + .10, estimate["mean"]),
                            xytext=(6, 3), textcoords="offset points", fontsize=8)
            for run in pilots:
                if run["dataset"] == dataset:
                    ax.scatter(index + .23, run[metric], facecolors="none", edgecolors=COLORS["narrow"],
                               marker="D", zorder=3)
        if any(run["device"] == device for dataset_runs in runs.values() for run in dataset_runs):
            ax.scatter([], [], marker="o", color=COLORS["tied"], label=f"Official {device.upper()}")
        if pilots:
            ax.scatter([], [], facecolors="none", edgecolors=COLORS["narrow"], marker="D", label="CPU pilot")
        ax.set(xticks=range(len(PAPER)), xticklabels=list(PAPER), xlim=(-.47, 1.55),
               ylabel=f"Test {metric.upper()} (lower is better)")
        ax.grid(axis="y", alpha=.20)
    axes[0].legend(loc="center right", fontsize=8, frameon=False)
    fig.suptitle("AAAI Table 2 and official-code reproduction (96 to 96, MS)")
    finish(fig, figures, "reproduction")


def learning_curves(groups, figures, stem, title):
    groups = [(label, runs) for label, runs in groups if runs]
    if not groups:
        return
    fig, axes = plt.subplots(2, len(groups), squeeze=False, figsize=(3.8 * len(groups), 5.3),
                             layout="constrained")
    for col, (label, runs) in enumerate(groups):
        count = len(runs)
        for row, metric in enumerate(("train_mse", "val_mse")):
            ax = axes[row, col]
            used = set()
            for run in runs:
                history = run["history"]
                method = run.get("method", "")
                tag = NAMES[method] if method else f'{run["device"].upper()} {run["seed"]}'
                ax.plot([item["epoch"] for item in history], [item[metric] for item in history],
                        alpha=.85 if count <= 3 else .60, linewidth=1.4, color=COLORS.get(method),
                        label=tag if tag not in used else None)
                used.add(tag)
            ax.set_ylabel("Train MSE" if row == 0 else "Validation MSE")
            ax.grid(alpha=.20)
            if row == 0:
                ax.set_title(label)
                ax.legend(fontsize=8, frameon=False)
            else:
                ax.set_xlabel("Epoch")
    fig.suptitle(title)
    finish(fig, figures, stem)


def controlled_figure(groups, figures, stem):
    fig, axes = plt.subplots(len(groups), 3, squeeze=False, figsize=(10, 3.1 * len(groups)),
                             layout="constrained")
    for row, (label, by_method, paired) in enumerate(groups):
        for col, key in enumerate((*METRICS, "params")):
            ax = axes[row, col]
            if col < 2:
                ax.axhline(0, color="#748496", linewidth=.8)
                for i, method in enumerate(GATE_METHODS[1:]):
                    pairs = paired[method]["runs"]
                    values = [pair[f"{key}_delta"] for pair in pairs]
                    if not values:
                        continue
                    offsets = [(j - (len(values)-1)/2) * .06 for j in range(len(values))]
                    ax.scatter([i + offset - .09 for offset in offsets], values,
                               color=COLORS[method], alpha=.48, s=24)
                    stat = paired[method]["stats"][f"{key}_delta"]
                    ax.errorbar(i + .13, stat["mean"], yerr=stat["sample_sd"], fmt="D",
                                color=COLORS[method], capsize=4, markersize=5)
                original = describe([run[key] for run in by_method["original"]])["mean"]
                labels = []
                for method in GATE_METHODS[1:]:
                    variant = describe([run[key] for run in by_method[method]])["mean"]
                    labels.append(f"{NAMES[method]}\n{variant:.5f}" if variant is not None else NAMES[method])
                ax.set(xticks=[0, 1], xticklabels=labels, xlim=(-.5, 1.5),
                       ylabel="Paired test difference")
                if original is not None:
                    ax.set_xlabel(f"XLinear mean: {original:.5f}")
                ax.set_title(f"{label.split()[0]}  ·  {key.upper()} vs XLinear")
            else:
                for i, method in enumerate(GATE_METHODS):
                    if by_method[method]:
                        value = by_method[method][0]["params"] / 1000
                        ax.bar(i, value, color=COLORS[method], width=.6)
                        ax.annotate(f"{value:.1f}k", (i, value), xytext=(0, 3),
                                    textcoords="offset points", ha="center", fontsize=8)
                ax.set(xticks=range(3), xticklabels=[NAMES[m] for m in GATE_METHODS],
                       ylabel="Parameters (thousands)")
                ax.set_title(f"{label.split()[0]}  ·  Parameter ablation")
                ax.margins(y=.17)
            ax.grid(axis="y", alpha=.20)
    fig.suptitle("Fixed 30 epochs  ·  Dots are paired seeds, diamonds are means ± sample SD")
    finish(fig, figures, stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2025, 2026, 2027])
    args = parser.parse_args()
    args.figures.mkdir(parents=True, exist_ok=True)
    official, pilots = official_runs(args.logs)
    all_controlled = list(controlled_runs(args.logs))
    order = {seed: i for i, seed in enumerate(args.seeds)}
    run_key = lambda run: (order.get(run["seed"], len(order)), run["seed"])
    result = {
        "device": args.device, "seed_order": args.seeds,
        "paper": {"doi": "10.1609/aaai.v40i24.39121", "table": 2, "task": "96 to 96, MS",
                  "link": "https://ojs.aaai.org/index.php/AAAI/article/download/39121/43083#page=5",
                  "values": PAPER},
        "official": {}, "official_pilots": [run_without_history(run) for run in pilots],
        "controlled": {},
    }
    curves, ablation = [], []
    for dataset, values in PAPER.items():
        runs = sorted([run for run in official[dataset] if run["device"] == args.device], key=run_key)
        official[dataset] = runs
        aggregate = stats(runs, (*METRICS, "epochs", "best_epoch", "epoch_seconds_sum"))
        comparison = {}
        for metric in METRICS:
            current = aggregate[metric]["mean"]
            if current is not None:
                reference = values[metric]
                comparison[metric] = {"absolute_delta": current - reference,
                                      "error_delta_pct": 100 * (current / reference - 1),
                                      "paper_div_run_pct": 100 * reference / current}
        result["official"][dataset] = {"runs": [run_without_history(run) for run in runs],
                                        "stats": aggregate, "comparison_to_paper": comparison}

        by_method = {
            method: sorted([run for run in all_controlled if run["dataset"] == dataset
                            and run["device"] == args.device and run["method"] == method], key=run_key)
            for method in METHODS
        }
        controlled_keys = (*METRICS, "test_rmse", "params", "seconds", "epochs",
                           "best_epoch", "updates", "peak_allocated_mib")
        paired = {method: pair_effects(by_method["original"], by_method[method])
                  for method in GATE_METHODS[1:]}
        result["controlled"][dataset] = {
            "methods": {method: {"runs": [run_without_history(run) for run in runs],
                                 "stats": stats(runs, controlled_keys)}
                        for method, runs in by_method.items()},
            "paired_effects": paired,
        }
        gate_runs = [run for method in GATE_METHODS for run in by_method[method]]
        if gate_runs:
            label = f"{dataset} ({args.device.upper()})"
            curves.append((label, gate_runs))
            ablation.append((label, by_method, paired))

    with (args.logs / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
        file.write("\n")
    reproduction_figure(official, pilots, args.figures, args.device)
    learning_curves([
        (dataset, official[dataset] or [run for run in pilots if run["dataset"] == dataset])
        for dataset in PAPER
    ], args.figures, "official-learning-curves", "Official-code learning curves")
    if ablation:
        controlled_figure(ablation, args.figures, "controlled-ablation")
        learning_curves(curves, args.figures, "controlled-learning-curves",
                        "Fixed-budget learning curves (30 epochs, all completed seeds)")


if __name__ == "__main__":
    main()
