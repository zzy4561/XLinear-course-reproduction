"""Build XLinear/SPEE tables and figures from the available MS 96→96 logs."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import statistics
from tempfile import NamedTemporaryFile


PACKAGE = Path(__file__).resolve().parents[1]
PAPER = PACKAGE.parent / "xian/work/dl-full-audit/published_scores.tsv"
DATASETS = {"etth1": "ETTh1", "etth2": "ETTh2", "425012": "DO425012"}
METHODS = {
    "original": "XLinear", "spee": "SPEE", "spee-mean": "Mean only",
    "spee-logstd": "Log-SD only", "spee-constant": "Constant stats",
    "no-exog-norm": "No exogenous instance norm",
}
METRICS = ("mse", "mae")
PAPER_TABLES = {"etth1": "2", "etth2": "2", "425012": "3"}


def paper_scores(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {
            row["dataset"].lower().removeprefix("do"): {metric: float(row[metric]) for metric in METRICS}
            for row in csv.DictReader(stream, delimiter="\t")
            if row["model"] == "XLinear" and row["mode"] == "MS"
            and row["lookback"] == row["horizon"] == "96"
            and row["table"] == PAPER_TABLES.get(row["dataset"].lower().removeprefix("do"))
        }


def finite(record, key):
    value = record.get(key)
    return isinstance(value, (int, float)) and math.isfinite(value)


def read_run(path):
    if {"acceptance", "smoke", "smokes"} & {part.casefold() for part in path.parts[:-1]}:
        return None
    with path.open(encoding="utf-8") as stream:
        try:
            first = json.loads(stream.readline())
        except ValueError:
            return None
        if not isinstance(first, dict) or first.get("event") != "start" or first.get("smoke"):
            return None
        if (finite(first, "max_epochs") and finite(first, "author_max_epochs")
                and first["max_epochs"] < first["author_max_epochs"]):
            return None
        dataset = str(first.get("dataset", "")).lower().removeprefix("do")
        if (dataset not in DATASETS or first.get("features") != "MS"
                or (first.get("input_length"), first.get("horizon")) != (96, 96)
                or first.get("model") != "XLinear" or first.get("activation") != "sigmoid"
                or first.get("method") not in METHODS or first.get("protocol") not in ("official", "controlled")):
            return None
        history = []
        last = first
        for line in stream:
            try:
                last = json.loads(line)
            except ValueError:
                last = {}
                break
            if not isinstance(last, dict):
                last = {}
                break
            if last.get("event") == "epoch" and all(finite(last, key) for key in ("epoch", "train_mse", "val_mse")):
                history.append(last)
    complete = (
        isinstance(first.get("seed"), int) and last.get("event") == "result" and not last.get("smoke")
        and all(last.get(key) == first.get(key) for key in ("dataset", "method", "seed", "protocol"))
        and all(finite(last, f"test_{metric}") for metric in METRICS)
    )
    return dict(dataset=dataset, first=first, history=history, result=last if complete else None, path=path)


def scan(paths):
    chosen = {}
    invalid = 0
    for path in sorted({path for root in paths for path in root.rglob("*.jsonl")}):
        try:
            run = read_run(path)
            if not run or not isinstance(run["first"].get("seed"), int):
                continue
            first = run["first"]
            key = (run["dataset"], first["protocol"], first["method"], first["seed"])
            priority = (run["result"] is not None, path.stat().st_mtime_ns)
        except (OSError, UnicodeError):
            invalid += 1
            continue
        if key not in chosen or priority > chosen[key][0]:
            chosen[key] = (priority, run)
    return {key: item[1] for key, item in sorted(chosen.items())}, invalid


def same_budget(original, variant):
    first, second = original["first"], variant["first"]
    left, right = original["result"], variant["result"]
    return (
        all(first.get(field) == second.get(field)
            for field in ("device", "hardware", "torch_version", "batch_size", "data_sha256", "recipe_sha256",
                          "model_sha256", "window_layout", "implementation", "cuda_graph", "microbatch_size",
                          "optimizer_variant", "ms_efficient_channel_gate"))
        and left.get("test_windows") == right.get("test_windows")
        and left.get("updates") is not None and left["updates"] == right.get("updates")
    )


def all_pairs(runs):
    pairs = {}
    mismatches = []
    for (dataset, protocol, method, seed), variant in runs.items():
        if protocol != "controlled" or method == "original" or not variant["result"]:
            continue
        original = runs.get((dataset, protocol, "original", seed))
        if not original or not original["result"]:
            continue
        if not same_budget(original, variant):
            mismatches.append({"dataset": dataset, "method": method, "seed": seed})
            continue
        pairs.setdefault((dataset, method), []).append((seed, original["result"], variant["result"]))
    return pairs, mismatches


def sample_sd(values):
    return statistics.stdev(values) if len(values) > 1 else None


def write_csv(path, columns, rows):
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8-sig", newline="", delete=False) as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    Path(stream.name).replace(path)


def write_tables(output, runs, pairs, paper):
    columns = ["dataset", "protocol", "method", "seed", "status", "last_epoch", "best_epoch", "updates",
               "batch_size", "test_windows", "params", "seconds", "peak_allocated_mib", "log"]
    score_fields = [f"{scope}_{metric}" for scope in ("test", "paper") for metric in METRICS]
    rows = []
    for (dataset, protocol, method, seed), run in runs.items():
        result = run["result"] or {}
        history = run["history"]
        reference = paper.get(dataset, {})
        rows.append([dataset, protocol, method, seed, "completed" if result else "incomplete",
                     history[-1]["epoch"] if history else None, result.get("best_epoch"), result.get("updates"),
                     run["first"].get("batch_size"), result.get("test_windows"), result.get("params"),
                     result.get("seconds"), result.get("peak_allocated_mib"), str(run["path"]),
                     *(result.get(f"test_{metric}") for metric in METRICS),
                     *(reference.get(metric) for metric in METRICS)])
    write_csv(output / "spee-runs.csv", columns + score_fields, rows)

    rows = []
    for (dataset, method), items in pairs.items():
        for metric in METRICS:
            base = [original[f"test_{metric}"] for _, original, _ in items]
            change = [variant[f"test_{metric}"] for _, _, variant in items]
            delta = [other - original for original, other in zip(base, change, strict=True)]
            rows.append([dataset, method, metric, len(items), " ".join(str(seed) for seed, _, _ in items),
                         statistics.mean(base), sample_sd(base), statistics.mean(change), sample_sd(change),
                         statistics.mean(delta), sample_sd(delta),
                         100 * statistics.mean(delta) / statistics.mean(base) if statistics.mean(base) else None])
    write_csv(output / "spee-paired.csv",
              ["dataset", "method", "metric", "n", "seeds", "original_mean", "original_sd", "variant_mean",
               "variant_sd", "delta_mean", "delta_sd", "relative_mean_delta_pct"], rows)


def make_figures(output, runs, pairs, paper):
    if not runs:
        return []
    os.environ.setdefault("MPLCONFIGDIR", str(PACKAGE / "reports/.matplotlib"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = {"original": "#42566e", "spee": "#167162"}
    core = {key: run for key, run in runs.items() if key[1] == "controlled" and key[2] in colors}
    generated = []
    if any(run["history"] for run in core.values()):
        fig, axes = plt.subplots(len(DATASETS), 2, figsize=(10, 7), layout="constrained")
        for ds, row in zip(DATASETS, axes, strict=True):
            for field, axis in zip(("train_mse", "val_mse"), row, strict=True):
                traces = [(key, run) for key, run in core.items() if key[0] == ds and run["history"]]
                for (_, _, method, _), run in traces:
                    history = run["history"]
                    axis.plot([item["epoch"] for item in history], [item[field] for item in history],
                              color=colors[method], alpha=0.73, linestyle="-" if run["result"] else "--")
                if not traces:
                    axis.text(0.5, 0.5, "Awaiting epoch logs", transform=axis.transAxes, ha="center")
                axis.set_title(f"{DATASETS[ds]}  |  {'Training' if field == 'train_mse' else 'Validation'} MSE")
                axis.set_xlabel("Epoch")
                axis.grid(alpha=0.2)
        fig.legend(handles=[Line2D([0], [0], color=color, label=METHODS[method])
                            for method, color in colors.items()], loc="outside lower center", ncols=2)
        fig.suptitle("Fixed-budget learning curves (one line per seed, dashed while incomplete)")
        save_figure(plt, fig, output, generated, "spee-learning-curves.png")

    core_pairs = {dataset: items for (dataset, method), items in pairs.items() if method == "spee"}
    if core_pairs:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for metric, axis in zip(METRICS, axes, strict=True):
            for index, dataset in enumerate(DATASETS):
                items = core_pairs.get(dataset, [])
                paper_value = paper.get(dataset, {}).get(metric)
                if paper_value is not None:
                    axis.scatter(index, paper_value, color="#222222", marker="x")
                for offset, method, item_index in ((-0.14, "original", 1), (0.14, "spee", 2)):
                    values = [pair[item_index][f"test_{metric}"] for pair in items]
                    if values:
                        axis.errorbar(index + offset, statistics.mean(values), yerr=sample_sd(values),
                                      fmt="o", color=colors[method], capsize=4)
            axis.set_xticks(range(len(DATASETS)), [f"{label}\n{len(core_pairs.get(ds, []))} pairs"
                                                   for ds, label in DATASETS.items()])
            axis.set_title(metric.upper())
            axis.grid(axis="y", alpha=0.25)
        handles = [Line2D([0], [0], marker="o", color=color, linestyle="None", label=METHODS[method])
                   for method, color in colors.items()]
        handles.append(Line2D([0], [0], marker="x", color="#222222", linestyle="None", label="Paper reference"))
        fig.legend(handles=handles, loc="outside lower center", ncols=3)
        fig.suptitle("Test scores from matched fixed-budget seeds (means ± sample SD)")
        save_figure(plt, fig, output, generated, "spee-paired-scores.png")

    ablation = {method: pairs.get(("425012", method), []) for method in METHODS if method != "original"}
    if any(ablation.values()):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
        for axis, metric in zip(axes, METRICS, strict=True):
            for index, items in enumerate(ablation.values()):
                values = [100 * (variant[f"test_{metric}"] - original[f"test_{metric}"]) / original[f"test_{metric}"]
                          for _, original, variant in items if original[f"test_{metric}"]]
                if values:
                    axis.scatter(values, [index] * len(values), color="#7eaea7", alpha=0.85)
                    axis.errorbar(statistics.mean(values), index, xerr=sample_sd(values),
                                  fmt="D", color=colors["spee"], capsize=4)
            axis.set_yticks(range(len(ablation)), [f"{METHODS[method]}  ({len(items)})"
                                                  for method, items in ablation.items()])
            axis.axvline(0, color="#42566e", linewidth=0.8)
            axis.set_xlabel(f"Paired {metric.upper()} change vs XLinear (%)")
            axis.grid(axis="x", alpha=0.25)
        fig.suptitle("DO425012 ablation (seeds in parentheses, negative means lower error)")
        save_figure(plt, fig, output, generated, "spee-do425012-ablation.png")
    return generated


def save_figure(plt, fig, output, generated, name):
    fig.savefig(output / name, dpi=170)
    plt.close(fig)
    generated.append(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs="+", type=Path, default=[PACKAGE / "results"])
    parser.add_argument("--paper", type=Path, default=PAPER)
    parser.add_argument("--output", type=Path, default=PACKAGE / "reports/spee")
    args = parser.parse_args()
    output = args.output.resolve()
    if output == PACKAGE or not output.is_relative_to(PACKAGE):
        parser.error("--output must be a subdirectory of 新方案")
    paper = paper_scores(args.paper)
    runs, unreadable = scan(args.logs)
    pairs, mismatches = all_pairs(runs)
    output.mkdir(parents=True, exist_ok=True)
    write_tables(output, runs, pairs, paper)
    generated = make_figures(output, runs, pairs, paper)
    status = dict(completed=sum(run["result"] is not None for run in runs.values()),
                  incomplete=sum(run["result"] is None for run in runs.values()), unreadable=unreadable,
                  paired_counts={f"{dataset}:{method}": len(items) for (dataset, method), items in pairs.items()},
                  mismatched_pairs=mismatches, figures=generated)
    (output / "spee-status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
