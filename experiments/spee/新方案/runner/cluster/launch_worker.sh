#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$1
node=$2
revision=$3
cd "$root"
exec 9>admin/launcher.lock
flock -n 9
if [[ $(cat /proc/sys/kernel/random/boot_id) != "$(cat admin/worker.boot-id)" ]]; then
    echo "Worker launch record belongs to another host boot" >&2
    exit 1
fi
trap 'code=$?; printf "%s %s returncode=%s\n" "$([[ $code == 0 ]] && echo exited || echo failed)" "$(date -Is)" "$code" > "$root/admin/worker.state"' EXIT
grep -q '^ready ' admin/environment.state
grep -q '^ready ' admin/workspace.state
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUTF8=1
export MPLCONFIGDIR="$root/admin/mpl" CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(cat admin/gpu-uuid.txt)
free=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=memory.free --format=csv,noheader,nounits)
minimum=5500
if [[ "$node" == backup ]]; then minimum=18000; fi
if (( free < minimum )); then
    printf 'Assigned GPU has %s MiB free; need %s MiB to start the isolated queue.\n' "$free" "$minimum" >&2
    exit 1
fi

python="$root/.venv/bin/python"
workspace="$root/workspace"
stage="$workspace/新方案"
data="$workspace/xian/work/dl12-data/dataset"
pems="$workspace/xian/work/dl-full-data/PEMS"
acceptance="$stage/results/cluster-acceptance/$node/$revision"
cd "$workspace"
if [[ ! -f "$root/admin/accepted-$revision" ]]; then
    printf 'validating %s\n' "$(date -Is)" > "$root/admin/worker.state"
    "$python" -B -u "$stage/runner/cluster/check_epoch_resume.py" --device cuda
    for entry in table23 table4; do
        "$python" -B -u "$stage/runner/run_spee.py" --repo "$stage/repository" \
            --data-root "$data" --pems-root "$pems" --group "$entry" --datasets etth1 \
            --input-lengths 96 --horizons 96 --models XLinear --protocol official \
            --methods original spee --seeds 2025 --device cuda --max-epochs 1 \
            --save-checkpoint --save-predictions 1 --resume-epochs --output "$acceptance/$entry"
    done
    "$python" -B - "$acceptance" <<'PY'
from pathlib import Path
import json
import math
import sys

root = Path(sys.argv[1])
accepted = set()
for log in root.rglob("*.jsonl"):
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    result = rows[-1]
    assert result["event"] == "result" and result["epochs"] == 1
    assert math.isfinite(result["test_mse"]) and math.isfinite(result["test_mae"])
    for artifact in ("checkpoint_file", "predictions_file"):
        assert Path(result[artifact]).stat().st_size > 0
    accepted.add((result["features"], result["method"]))
assert accepted == {(mode, method) for mode in ("MS", "M") for method in ("original", "spee")}, accepted
print("Accepted four real-data MS/M wiring checks.")
PY
    printf '%s\n' "$(date -Is)" > "$root/admin/accepted-$revision"
fi
printf 'running %s\n' "$(date -Is)" > "$root/admin/worker.state"
"$python" -B -u "$stage/runner/cluster/worker.py" --node "$node"
