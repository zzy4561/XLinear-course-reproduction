"""Replay XLinear Table 6's PatchTST/64 (+in) column with official PatchTST."""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path
from time import monotonic


WORK = Path(__file__).resolve().parents[1]
REVISION = "204c21efe0b39603ad6e2ca640ef5896646ab1a9"
LENGTHS = (96, 192, 336, 720)
DATASETS = {
    "ETTh1": ("ETTh1", "ETTh1.csv", 7, 4, 16, 128, "0.3", 100, "type3", "0.3"),
    "ETTh2": ("ETTh2", "ETTh2.csv", 7, 4, 16, 128, "0.3", 100, "type3", "0.3"),
    "ETTm1": ("ETTm1", "ETTm1.csv", 7, 16, 128, 256, "0.2", 20, "TST", "0.4"),
    "Weather": ("custom", "weather.csv", 21, 16, 128, 256, "0.2", 20, "type3", "0.3"),
}
PUBLISHED = {
    "ETTh1": ((0.370, 0.400), (0.413, 0.429), (0.422, 0.440), (0.447, 0.468)),
    "ETTh2": ((0.274, 0.337), (0.341, 0.382), (0.329, 0.384), (0.379, 0.422)),
    "ETTm1": ((0.293, 0.346), (0.333, 0.370), (0.369, 0.392), (0.416, 0.420)),
    "Weather": ((0.149, 0.198), (0.194, 0.241), (0.245, 0.282), (0.314, 0.334)),
}
METRICS = re.compile(r"^mse:([\d.eE+-]+), mae:([\d.eE+-]+), rse:", re.MULTILINE)


def plan_case(entrypoint, data_root, dataset, horizon, versions):
    data_type, filename, channels, heads, width, ff, dropout, patience, scheduler, pct_start = DATASETS[dataset]
    if not (data_root / filename).is_file():
        raise FileNotFoundError(data_root / filename)

    options = {
        "random_seed": 2021,
        "is_training": 1,
        "root_path": data_root,
        "data_path": filename,
        "model_id": f"{dataset}_512_{horizon}",
        "model": "PatchTST",
        "data": data_type,
        "features": "M",
        "seq_len": 512,
        "label_len": 48,
        "pred_len": horizon,
        "enc_in": channels,
        "e_layers": 3,
        "n_heads": heads,
        "d_model": width,
        "d_ff": ff,
        "dropout": dropout,
        "fc_dropout": dropout,
        "head_dropout": 0,
        "patch_len": 16,
        "stride": 8,
        "padding_patch": "end",
        "revin": 1,
        "des": "Exp",
        "train_epochs": 100,
        "patience": patience,
        "lradj": scheduler,
        "pct_start": pct_start,
        "itr": 1,
        "batch_size": 128,
        "learning_rate": "0.0001",
        "num_workers": 0,
    }
    command = [sys.executable, "-u", str(entrypoint)]
    for key, value in options.items():
        command.extend((f"--{key}", str(value)))

    mse, mae = PUBLISHED[dataset][LENGTHS.index(horizon)]
    return {
        "table": "6",
        "model": "PatchTST/64 (+in)",
        "dataset": dataset,
        "lookback": 512,
        "horizon": horizon,
        "seed": 2021,
        "upstream_commit": REVISION,
        "published": {"mse": mse, "mae": mae},
        "runtime": versions,
        "command": command,
    }


def write_result(path, result):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    staged.replace(path)


def run_case(out_dir, case):
    case_dir = out_dir / f"{case['dataset']}-L512-H{case['horizon']}-S2021"
    case_dir.mkdir(parents=True, exist_ok=True)
    for path in case_dir.glob("attempt-*/result.json"):
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous.get("status") == "complete" and previous["case"] == case:
            print(f"Complete {path.parent}", flush=True)
            return True

    attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=case_dir))
    result_path = attempt / "result.json"
    write_result(result_path, {"case": case, "status": "running"})
    print(f"Running {attempt}", flush=True)
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONIOENCODING": "utf-8"}
    started = monotonic()
    log_path = attempt / "native.log"
    with log_path.open("w", encoding="utf-8") as log:
        run = subprocess.run(case["command"], cwd=attempt, stdout=log, stderr=subprocess.STDOUT, env=env)
    match = METRICS.search(log_path.read_text(encoding="utf-8", errors="replace"))
    success = run.returncode == 0 and match is not None
    result = {
        "case": case,
        "status": "complete" if success else "failed",
        "elapsed_seconds": round(monotonic() - started, 3),
        "exit_code": run.returncode,
    }
    if success:
        result["measured"] = {"mse": float(match[1]), "mae": float(match[2])}
    write_result(result_path, result)
    print(f"{result['status'].capitalize()} {result_path}", flush=True)
    return success


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path(__file__).with_name("PatchTST-upstream"))
    parser.add_argument("--data-root", type=Path, default=WORK / "dl12-data" / "dataset")
    parser.add_argument("--out-dir", type=Path, default=WORK / "dl-full-results" / "table6-patchtst-native")
    parser.add_argument("--dataset", action="append", choices=DATASETS)
    parser.add_argument("--horizon", type=int, action="append", choices=LENGTHS)
    parser.add_argument("--dry-run", action="store_true", help="print the full command plan without training")
    args = parser.parse_args()

    upstream = args.upstream.resolve()
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        parser.error(f"PatchTST checkout must be at {REVISION}, found {revision}")
    if subprocess.run(["git", "-C", str(upstream), "diff", "--quiet", "HEAD", "--", "PatchTST_supervised"]).returncode:
        parser.error("PatchTST_supervised must match the pinned checkout")
    entrypoint = upstream / "PatchTST_supervised" / "run_longExp.py"
    versions = {"python": sys.version.split()[0]}
    for package in ("torch", "numpy", "pandas", "scikit-learn", "matplotlib"):
        versions[package] = version(package)
    plan = [
        plan_case(entrypoint, args.data_root.resolve(), dataset, horizon, versions)
        for dataset in (args.dataset or DATASETS)
        for horizon in (args.horizon or LENGTHS)
    ]
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    results = [run_case(args.out_dir.resolve(), case) for case in plan]
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
