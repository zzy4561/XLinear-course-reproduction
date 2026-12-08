"""Export completed comparator replays and coverage without changing experiment logs."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import tempfile
from zipfile import BadZipFile


WORK = Path(__file__).resolve().parents[1]
TABLES = {
    "table2": ("2", {"TimeMixer"}),
    "table3": ("3", {"TimeXer", "iTransformer", "PatchTST"}),
    "table5": ("5", {"TimeXer", "PatchTST"}),
}
PROFILES = {
    "figure1": ("electricity", "MS", (96,), (96, 192, 336, 720), 4,
                ("TimeXer", "TimeMixer", "iTransformer", "RLinear", "PatchTST", "Crossformer", "DLinear")),
    "figure4": ("weather", "M", (96,), (96,), 128,
                ("TimeXer", "TimeMixer", "iTransformer", "RLinear", "PatchTST", "Crossformer", "TiDE", "DLinear")),
    "figure8": ("weather", "M", (96, 192, 384, 768, 1536), (96,), 32,
                ("TimeXer", "TimeMixer", "iTransformer", "RLinear", "PatchTST", "TiDE", "DLinear")),
}
FIGURE_ACCURACY = {"figure4-accuracy": PROFILES["figure4"]}
EXAMPLES = {
    "figure3": ("electricity", "M", ("TimeXer", "TimeMixer", "iTransformer", "PatchTST", "DLinear")),
    "figure5": ("pems03", "MS", ("TimeXer", "PatchTST")),
}
FIGURE5_TRACE_INDICES = (2240, 4160)
FIGURE5_BATCH_SIZE = 32
METRICS = ("mse", "mae", "nse", "kge", "mape")
SOURCE_PAPER = "https://arxiv.org/html/2601.09237v1#S4"
TIMEXER_PAPER = "https://arxiv.org/abs/2402.19072"


def number(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def shown_path(path):
    path = path.resolve()
    return path.relative_to(WORK).as_posix() if path.is_relative_to(WORK) else path.as_posix()


def case_key(group, dataset, model, seq_len, horizon):
    return group.lower(), dataset.lower(), model, int(seq_len), int(horizon)


def expected_figure_cases(specs):
    for group, (dataset, mode, lengths, horizons, batch_size, models) in specs.items():
        for length in lengths:
            for horizon in horizons:
                for model in models:
                    yield case_key(group, dataset, model, length, horizon), mode, batch_size


def expected_examples():
    for group, (dataset, mode, models) in EXAMPLES.items():
        for model in models:
            yield case_key(group, dataset, model, 96, 96), mode


def read_references(path):
    references = []
    groups = {table: (group, models) for group, (table, models) in TABLES.items()}
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            if row["table"] not in groups or row["model"] == "XLinear":
                continue
            group, models = groups[row["table"]]
            key = case_key(group, row["dataset"], row["model"], row["lookback"], row["horizon"])
            references.append((key, row, row["model"] in models))
    return references


def finished_log(path, seed):
    try:
        payload = path.read_bytes()
    except OSError:
        return None, "unreadable"
    lines = payload.splitlines()
    if not lines:
        return None, "incomplete"
    try:
        first, last = json.loads(lines[0]), json.loads(lines[-1])
    except (ValueError, UnicodeDecodeError):
        return None, "incomplete"
    if not isinstance(first, dict) or not isinstance(last, dict):
        return None, "incomplete"
    if first.get("smoke") or last.get("smoke"):
        return None, "smoke"
    if first.get("event") != "start" or last.get("event") != "result":
        return None, "incomplete"
    fields = ("group", "dataset", "model", "seq_len", "horizon", "seed")
    if any(first.get(field) is None or first[field] != last.get(field) for field in fields):
        return None, "inconsistent"
    if last["seed"] != seed:
        return None, "other_seed"
    if last.get("group") in PROFILES:
        if (last.get("device") != "cuda" or (last.get("profile_iterations") or 0) < 100
                or (last.get("profile_warmup") or 0) < 10
                or number(last.get("training_ms_per_iter")) is None):
            return None, "profile_protocol_mismatch"
    elif number(last.get("test_mse")) is None or number(last.get("test_mae")) is None:
        return None, "missing_scores"
    return last, None


def failure_type(reason):
    message = reason.lower()
    if ("parsererror" in message and "memory" in message) or "defaultcpuallocator" in message:
        return "host_memory"
    if "cuda" in message and ("out of memory" in message or "alloc_failed" in message):
        return "cuda_oom"
    if "memoryerror" in message or "out of memory" in message:
        return "memory_unspecified"
    if "filenotfounderror" in message:
        return "file_missing"
    return "other"


def read_failures(path):
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        try:
            device, group, dataset, model, length, horizon, reason = json.loads(line)
            key = case_key(group, dataset, model, length, horizon)
        except (TypeError, ValueError):
            continue
        yield key, {"device": device, "failure_type": failure_type(reason),
                    "reason": reason, "log": shown_path(path)}


def artifact(log, record):
    path = log.with_suffix(".predictions.npz")
    indices = record.get("prediction_indices")
    if not indices or not path.is_file():
        return None
    import numpy as np

    try:
        with np.load(path, allow_pickle=False) as archive:
            raw_indices = archive["test_indices"]
            if raw_indices.ndim != 1 or not np.issubdtype(raw_indices.dtype, np.integer):
                return None
            selected = raw_indices.tolist()
            if selected != sorted(set(indices)):
                return None
            for field, width in (("history", record["seq_len"]), ("predictions", record["horizon"]),
                                 ("targets", record["horizon"])):
                values = archive[field]
                if values.shape != (len(selected), width) or not np.isfinite(values).all():
                    return None
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile):
        return None
    return {"artifact": shown_path(path), "test_indices": selected}


def inventory(paths, seed):
    completed, failures, ignored = {}, {}, {}
    inputs = sorted({path.resolve() for root in paths for path in root.rglob("*.jsonl")})
    failure_logs = sorted((path for path in inputs if path.name == "failures.jsonl"),
                          key=lambda path: path.stat().st_mtime_ns)
    for path in failure_logs:
        for key, value in read_failures(path):
            failures.setdefault(key, []).append(value)
    for path in inputs:
        if path.name == "failures.jsonl":
            continue
        record, reason = finished_log(path, seed)
        if reason:
            ignored[reason] = ignored.get(reason, 0) + 1
            continue
        key = case_key(record["group"], record["dataset"], record["model"], record["seq_len"], record["horizon"])
        entry = {"record": record, "path": path, "mtime": path.stat().st_mtime, "predictions": artifact(path, record)}
        completed.setdefault(key, []).append(entry)
    for entries in completed.values():
        entries.sort(key=lambda entry: (entry["mtime"], str(entry["path"])), reverse=True)
    return completed, failures, ignored


def base_row(key, mode):
    group, dataset, model, lookback, horizon = key
    return dict(group=group, dataset=dataset, mode=mode, lookback=lookback, horizon=horizon, model=model)


def add_result(row, entry, failed):
    if not entry:
        row.update(status="failed" if failed else "pending", failure_attempts=len(failed),
                   latest_failure_type=failed[-1]["failure_type"] if failed else None)
        return row
    result = entry["record"]
    row.update(
        status="completed", raw_log=shown_path(entry["path"]), device=result["device"],
        seed=result["seed"], torch_version=result.get("torch_version"), repo_commit=result["repo_commit"],
        architecture_recipe=result["architecture_recipe"], author_recipe=result["author_recipe"],
        data_sha256=result["data_sha256"],
        batch_size=result["effective_config"]["batch_size"], microbatch_size=result.get("microbatch_size"),
        failure_attempts=len(failed),
    )
    return row


def matches(entries, mode, batch_size=None):
    return [
        entry for entry in entries if entry["record"].get("features") == mode
        and (batch_size is None or entry["record"]["effective_config"]["batch_size"] == batch_size)
    ]


def make_tests(references, completed, failures):
    for key, reference, planned in references:
        mode = reference["mode"]
        row = base_row(key, mode)
        row.update(
            published_dataset=reference["dataset"], published_table=reference["table"],
            published_source=SOURCE_PAPER,
            comparison_role="reconstructed_replay" if planned else "published_reference_only",
            original_reference_source=TIMEXER_PAPER if key[0] == "table2" and not planned else SOURCE_PAPER,
        )
        candidates = matches(completed.get(key, []), mode) if planned else []
        entry = candidates[0] if candidates else None
        if planned:
            add_result(row, entry, failures.get(key, []))
        else:
            row["status"] = "reference_only"
        for metric in METRICS:
            published = number(reference[metric])
            measured = number(entry["record"].get(f"test_{metric}")) if entry else None
            row[f"paper_{metric}"] = published
            row[f"local_{metric}"] = measured
            row[f"local_minus_paper_{metric}"] = measured - published if measured is not None and published is not None else None
        row["local_test_windows"] = entry["record"]["test_windows"] if entry else None
        row["local_epochs"] = entry["record"]["epochs"] if entry else None
        row["complete_local_runs_for_case"] = len(candidates)
        yield row


def make_profiles(completed, failures):
    for key, mode, batch_size in expected_figure_cases(PROFILES):
        row = base_row(key, mode)
        row.update(comparison_role="reconstructed_cuda_profile", expected_batch_size=batch_size,
                   published_source=SOURCE_PAPER)
        candidates = matches(completed.get(key, []), mode, batch_size)
        entry = candidates[0] if candidates else None
        add_result(row, entry, failures.get(key, []))
        if entry:
            record = entry["record"]
            for field in ("training_ms_per_iter", "peak_allocated_gb", "peak_reserved_gb",
                          "performance_scope", "profile_iterations", "profile_warmup"):
                row[field] = record[field]
        yield row


def make_figure_accuracy(completed, failures):
    for key, mode, batch_size in expected_figure_cases(FIGURE_ACCURACY):
        row = base_row(key, mode)
        row.update(comparison_role="reconstructed_figure_accuracy", expected_batch_size=batch_size,
                   published_source=SOURCE_PAPER,
                   settings_source="Same model-specific Weather preset as timing; exact figure hyperparameters unpublished")
        candidates = matches(completed.get(key, []), mode, batch_size)
        entry = candidates[0] if candidates else None
        add_result(row, entry, failures.get(key, []))
        if entry:
            record = entry["record"]
            for field in ("test_mse", "test_mae", "test_windows", "epochs"):
                row[f"local_{field}"] = record[field]
        yield row


def make_examples(completed, failures):
    for key, mode in expected_examples():
        row = base_row(key, mode)
        row.update(comparison_role="reconstructed_test_forecast", published_source=SOURCE_PAPER)
        if key[0] == "figure5":
            row.update(expected_batch_size=FIGURE5_BATCH_SIZE, required_test_indices=FIGURE5_TRACE_INDICES)
            candidates = matches(completed.get(("table5", *key[1:]), []), mode, FIGURE5_BATCH_SIZE)
            candidates += matches(completed.get(key, []), mode, FIGURE5_BATCH_SIZE)
            required = set(FIGURE5_TRACE_INDICES)
        else:
            candidates = matches(completed.get(key, []), mode)
            required = set()
        entry = next((item for item in candidates if item["predictions"]
                      and required.issubset(item["predictions"]["test_indices"])), None)
        add_result(row, entry, failures.get(key, []))
        if entry:
            row.update(entry["predictions"], trace_origin_group=entry["record"]["group"])
        elif candidates:
            row["reason"] = ("no valid saved trace contains both required test indices"
                             if required else "completed model run has no saved example trace")
        yield row


def coverage(rows):
    counts = {}
    for row in rows:
        group = counts.setdefault(row["group"], dict(expected=0, completed=0, failed=0, pending=0, reference_only=0))
        group[row["status"]] += 1
        if row["status"] != "reference_only":
            group["expected"] += 1
    return counts


def failure_summary(failures, rows):
    status = {
        case_key(row["group"], row["dataset"], row["model"], row["lookback"], row["horizon"]): row["status"]
        for row in rows
    }
    events, unresolved = {}, {}
    details = []
    for key, attempts in failures.items():
        latest_type = attempts[-1]["failure_type"]
        resolved = status.get(key) == "completed"
        for attempt in attempts:
            kind = attempt["failure_type"]
            events[kind] = events.get(kind, 0) + 1
        if not resolved:
            unresolved[latest_type] = unresolved.get(latest_type, 0) + 1
        details.append(dict(base_row(key, None), status="recovered" if resolved else "unresolved",
                            attempts=attempts))
    return dict(
        failed_attempts=sum(events.values()), unique_cases_with_failures=len(failures),
        unresolved_cases=sum(unresolved.values()), attempts_by_type=events,
        unresolved_cases_by_latest_type=unresolved, cases=details,
    )


def write_atomically(path, writer):
    with tempfile.NamedTemporaryFile(dir=path.parent, encoding="utf-8", newline="", delete=False, mode="w") as stream:
        writer(stream)
    Path(stream.name).replace(path)


def write_rows(path, rows):
    def write(stream):
        fields = list(dict.fromkeys(field for row in rows for field in row))
        output = csv.DictWriter(stream, fields, delimiter="\t")
        output.writeheader()
        output.writerows(rows)
    write_atomically(path, write)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs="+", type=Path, default=[WORK / "dl-full-results/externals"])
    parser.add_argument("--published", type=Path, default=WORK / "dl-full-audit/published_scores.tsv")
    parser.add_argument("--output", type=Path, default=WORK / "dl-full-results/report")
    parser.add_argument("--seed", type=int, default=2025)
    args = parser.parse_args()
    references = read_references(args.published)
    completed, failures, ignored = inventory(args.logs, args.seed)
    tests = list(make_tests(references, completed, failures))
    profiles = list(make_profiles(completed, failures))
    figure_accuracy = list(make_figure_accuracy(completed, failures))
    examples = list(make_examples(completed, failures))
    summary = dict(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        experiment="XLinear comparator replays",
        seed=args.seed, source_paper=SOURCE_PAPER, published_table_source=shown_path(args.published),
        log_roots=[shown_path(path) for path in args.logs],
        tests=coverage(tests), profiles=coverage(profiles), figure_accuracy=coverage(figure_accuracy),
        examples=coverage(examples), failures=failure_summary(failures, tests + profiles + figure_accuracy + examples),
        ignored_logs=ignored,
        duplicate_completed_logs=sum(len(entries) - 1 for entries in completed.values()),
        interpretation="Local scores use upstream architecture recipes and the XLinear split/training protocol. "
                       "Published comparator settings are unreleased. Reference-only rows have no local score. "
                       "Local timing profiles run separately from accuracy experiments.",
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for label, rows in (("tests", tests), ("profiles", profiles), ("figure-accuracy", figure_accuracy),
                        ("examples", examples)):
        write_rows(args.output / f"externals-{label}.tsv", rows)
    write_atomically(args.output / "externals-coverage.json",
                     lambda stream: json.dump(summary, stream, indent=2, ensure_ascii=False))
    print(json.dumps({field: summary[field] for field in (
        "tests", "profiles", "figure_accuracy", "examples", "ignored_logs",
    )}, indent=2))


if __name__ == "__main__":
    main()
