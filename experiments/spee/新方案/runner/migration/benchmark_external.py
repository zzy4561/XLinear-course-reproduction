"""Measure short, real-data runs of the frozen external baselines."""

import argparse
from contextlib import redirect_stdout
from functools import partial
import json
from pathlib import Path
from statistics import median
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


DIRECTORY = Path(__file__).resolve().parent
RUNNER = DIRECTORY.parent
sys.path.insert(0, str(RUNNER))
import campaign


STAGES = RUNNER / "cluster/shards.json"
SUITE = DIRECTORY / "suite.json"
ARCHIVED = campaign.WORK / "dl-full-baselines"
OUTPUT = campaign.PROJECT / "results/migration"


def selected_jobs(args):
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    workloads = [row for row in suite["workloads"] if row["kind"] == "external"]
    identifiers = {row["id"] for row in workloads}
    if args.workload and set(args.workload) - identifiers:
        raise ValueError("Unknown external workload: " + ", ".join(sorted(set(args.workload) - identifiers)))
    jobs = {}
    for path in (STAGES.with_name("shards.reference.json"), STAGES):
        if path.is_file():
            nodes = json.loads(path.read_text(encoding="utf-8"))["nodes"]
            jobs.update({job["task_id"]: job for node in nodes.values() for job in node["external"]})
    selected = [row for row in workloads if not args.workload or row["id"] in args.workload]
    missing = {row["task_id"] for row in selected if row["task_id"] not in jobs}
    if missing:
        raise ValueError("Frozen external settings are missing: " + ", ".join(sorted(missing)))
    return suite, [(row, jobs[row["task_id"]]) for row in selected]


def execution_options(job, execution):
    return job["options"] if execution == "frozen" else [
        option for option in job["options"] if option != "--cuda-graph"]


def invocation(job, directory, steps, eval_batches, execution):
    command = [str(ARCHIVED / "run_baselines.py"), "--device", "cuda", "--group", job["group"],
               "--datasets", job["dataset"], "--models", job["model"], "--input-lengths", str(job["lookback"]),
               "--horizons", str(job["horizon"]), "--output", str(directory), "--max-epochs", "1",
               "--max-train-batches", str(steps), "--max-eval-batches", str(eval_batches), *execution_options(job, execution)]
    if job["batch"] is not None:
        command.extend(["--batch-size", str(job["batch"])])
    return command


def batch_counts(native, job):
    args = SimpleNamespace(group=job["group"], datasets=[job["dataset"]], models=[job["model"]],
                           horizons=[job["horizon"]], input_lengths=[job["lookback"]],
                           data_root=campaign.DATA, pems_root=campaign.PEMS)
    matches = list(native.cases(args))
    if len(matches) != 1:
        raise ValueError(f"Expected one frozen case for {job['task_id']}")
    dataset, model, length, batch, path, author, _ = matches[0]
    config, _, _ = native.model_config(model, dataset, author, native.default_options(), length, job["batch"] or batch)
    loader = native.read_module("migration_xlinear_data", native.AUTHOR / "data_provider/data_loader.py")
    loader.time_features = native.read_module("migration_xlinear_calendar", native.AUTHOR / "utils/timefeatures.py").time_features
    splits = native.datasets_from(path, config, loader)
    return dict(batch=config.batch_size, **{f"{split}_batches": len(values) // config.batch_size
                                         for split, values in splits.items()})


def trial(native, torch, device, job, trial_root, steps, eval_batches, execution):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    command = invocation(job, trial_root / "result", steps, eval_batches, execution)
    trial_root.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    with (trial_root / "stdout.log").open("w", encoding="utf-8") as stream:
        with patch.object(sys, "argv", command), redirect_stdout(stream):
            native.main()
    torch.cuda.synchronize(device)
    wall = time.perf_counter() - started
    result = trial_root / "result" / f"{job['task_id']}.jsonl"
    rows = [json.loads(line) for line in result.read_text(encoding="utf-8").splitlines()]
    start, end = rows[0], rows[-1]
    if (start.get("event") != "start" or end.get("event") != "result" or
            not start.get("smoke") or end.get("epochs") != 1 or end.get("updates") != steps or
            not campaign.valid_number(end.get("training_seconds")) or not campaign.valid_number(end.get("seconds"))):
        raise RuntimeError(f"Short timing run did not complete the expected {steps} optimizer updates")
    return dict(updates=end["updates"], train_seconds=end["training_seconds"], reported_seconds=end["seconds"],
                wall_seconds=wall, peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30,
                test_mse=end["test_mse"], batch=start["effective_config"]["batch_size"],
                data_sha256=start["data_sha256"])


def measure(observe, job, repetitions, warmup, steps, eval_batches, stage):
    pairs = []
    for repeat in range(repetitions):
        before = observe(job, stage / f"{repeat + 1}-short", warmup, eval_batches)
        after = observe(job, stage / f"{repeat + 1}-long", warmup + steps, eval_batches)
        if (before["batch"], before["data_sha256"]) != (after["batch"], after["data_sha256"]):
            raise ValueError("Timing runs did not share the same data and batch")
        pairs.append((before, after))
    step_times = [(after["train_seconds"] - before["train_seconds"]) / steps for before, after in pairs]
    if any(value <= 0 for value in step_times):
        raise ValueError("Short-run timing was unstable. Increase --timed-updates and repeat")
    remainder = median(max(0., after["reported_seconds"] - after["train_seconds"]) for _, after in pairs)
    return dict(fit=True, status="complete", method=job["model"], mode=job["mode"],
                train_seconds_per_step=median(step_times), validation_and_test_seconds=remainder,
                startup_seconds=median(max(0., after["wall_seconds"] - after["reported_seconds"]) for _, after in pairs),
                peak_allocated_gib=max(run["peak_allocated_gib"] for pair in pairs for run in pair),
                ms_per_update_samples=[value * 1000 for value in step_times], trials=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=SUITE)
    parser.add_argument("--workload", nargs="+", help="Select external IDs from suite.json")
    parser.add_argument("--device", help="Allocated PyTorch device, such as cuda:0")
    parser.add_argument("--output", type=Path, help="Write the timing JSON under 新方案/results/migration/")
    parser.add_argument("--execution", choices=("frozen", "eager"), default="frozen")
    parser.add_argument("--warmup-updates", type=int, default=8)
    parser.add_argument("--timed-updates", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if min(args.warmup_updates, args.timed_updates, args.eval_batches, args.repeats) < 1:
        parser.error("Update counts, evaluation batches and repetitions must be positive")
    suite, jobs = selected_jobs(args)
    if args.plan:
        for row, job in jobs:
            print(row["id"], job["task_id"], args.execution, " ".join(execution_options(job, args.execution)), sep="\t")
        return
    if not args.device or not args.output:
        parser.error("Choose --device cuda:<index> and --output, or use --plan")
    output = args.output.resolve()
    if output.exists() or not output.is_relative_to(OUTPUT.resolve()) or output.suffix != ".json":
        parser.error("Use a new JSON path under 新方案/results/migration/")

    import torch
    from benchmark import idle_check, require_training
    sys.path.insert(0, str(ARCHIVED))
    import run_baselines as native

    device = torch.device(args.device)
    if device.type != "cuda" or device.index is None or not torch.cuda.is_available():
        parser.error("Select an available PyTorch training device with an explicit cuda index")
    torch.cuda.set_device(device)
    backend = "rocm" if torch.version.hip else "cuda"
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid) if getattr(properties, "uuid", None) else None
    with campaign.gpu_lock():
        idle_check(backend, uuid, allow_active=False)
        require_training(torch, device)
    observe = partial(trial, native, torch, device, execution=args.execution)
    output.parent.mkdir(parents=True, exist_ok=True)
    logs = output.parent / f"{output.stem}-trials"
    logs.mkdir(exist_ok=False)
    records = []
    for workload, job in jobs:
        row = dict(id=workload["id"], task_id=job["task_id"], kind="external", family=workload["family"],
                   method=job["model"], gpu_name=properties.name, device=args.device,
                   torch_version=str(torch.__version__), gpu_uuid=uuid,
                   execution="cuda-graph" if "--cuda-graph" in execution_options(job, args.execution) else "eager",
                   precision="fp32", protocol_match=args.execution == "frozen" or "--cuda-graph" not in job["options"])
        try:
            with campaign.gpu_lock():
                idle_check(backend, uuid, allow_active=False)
                sizes = batch_counts(native, job)
                maximum = min(sizes["train_batches"] - args.warmup_updates, args.timed_updates)
                if maximum <= 0 or min(sizes["val_batches"], sizes["test_batches"]) < args.eval_batches:
                    raise ValueError("Benchmark limits exceed available batches in the frozen data")
                result = measure(observe, job, args.repeats, args.warmup_updates, maximum,
                                 args.eval_batches, logs / workload["id"])
            elapsed = result.pop("validation_and_test_seconds")
            # Both truncated evaluation phases use the same number of batches.
            eval_step = elapsed / (2 * args.eval_batches)
            row.update(result, **sizes, val_seconds_per_step=eval_step, test_seconds_per_step=eval_step)
        except (RuntimeError, OSError, ValueError, SystemExit) as error:
            row.update(status="out-of-memory" if "out of memory" in str(error).lower() else "failed",
                       fit=False, error=f"{type(error).__name__}: {error}")
        records.append(row)
        temporary = output.with_suffix(".json.partial")
        temporary.write_text(json.dumps(dict(schema=1, suite_id=suite["suite_id"], precision="fp32", workloads=records),
                                        ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
        print(f'{row["id"]}: {row["status"]}', flush=True)
    return int(any(not row["fit"] for row in records))


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
