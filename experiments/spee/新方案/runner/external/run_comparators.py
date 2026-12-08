"""Run or audit archived comparator recipes with outputs isolated from xian."""

import argparse
from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys


PACKAGE = Path(__file__).resolve().parents[2]
ARCHIVE = PACKAGE.parent / "xian" / "work"
RUNNER = ARCHIVE / "dl-full-baselines"


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="forward comparator options to the archived runner",
                              allow_abbrev=False)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    run.add_argument("--plan", action="store_true")
    audit = commands.add_parser("audit", help="merge read-only archived and new results",
                                allow_abbrev=False)
    audit.add_argument("--output", type=Path, required=True)
    audit.add_argument("--seed", type=int, default=2025)
    audit.add_argument("--run-output", type=Path, nargs="+", default=[PACKAGE / "results/external"])
    args, extra = parser.parse_known_args()
    output = args.output.resolve()
    if output == PACKAGE or not output.is_relative_to(PACKAGE):
        parser.error("--output must be a subdirectory of 新方案")

    if args.command == "run":
        if any(flag.startswith("--") and "--output".startswith(flag.split("=", 1)[0])
               for flag in extra):
            parser.error("use the wrapper's explicit --output option")
        program = RUNNER / "run_baselines.py"
        options = [*extra, "--output", str(output), "--device", args.device]
        if args.plan:
            options.append("--plan")
    else:
        if extra:
            parser.error("unrecognized audit arguments: " + " ".join(extra))
        program = RUNNER / "summarize_external.py"
        inputs = [ARCHIVE / "dl-full-results/externals", *(path.resolve() for path in args.run_output)]
        options = ["--logs", *map(str, inputs), "--seed", str(args.seed), "--output", str(output)]

    if not program.is_file():
        parser.error(f"required archived runner is missing: {program}")
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    lock = nullcontext()
    if args.command == "run" and args.device == "cuda" and not args.plan:
        sys.path.insert(0, str(PACKAGE / "runner"))
        from campaign import gpu_lock
        lock = gpu_lock()
    with lock:
        return subprocess.run([sys.executable, "-B", "-u", str(program), *options], env=environment).returncode


if __name__ == "__main__":
    raise SystemExit(main())
