#!/usr/bin/env bash
set -euo pipefail
umask 077

root=$1
base_python=$2
cd "$root"
mkdir -p admin tmp python
exec 9>admin/environment.lock
flock -n 9
trap 'printf "failed %s\n" "$(date -Is)" > admin/environment.state' ERR
printf "setting-up %s\n" "$(date -Is)" > admin/environment.state

export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_CONFIG_FILE=/dev/null
export TMPDIR="$root/tmp" UV_PYTHON_INSTALL_DIR="$root/python"
export UV_CACHE_DIR="$root/tmp/uv-cache"

if [[ ! -x bootstrap/bin/uv ]]; then
    "$base_python" -m pip install --disable-pip-version-check --no-cache-dir \
        --index-url https://pypi.org/simple --target "$root/bootstrap" uv==0.11.17
fi
uv="$root/bootstrap/bin/uv"
export PYTHONPATH="$root/bootstrap"
"$uv" --no-config python install 3.11.15 --no-bin
if [[ ! -x "$root/.venv/bin/python" ]]; then
    "$uv" --no-config venv --managed-python --python 3.11.15 "$root/.venv"
fi
unset PYTHONPATH
"$root/.venv/bin/python" -B -c 'import sys; assert sys.version_info[:3] == (3, 11, 15)'
"$uv" --no-config pip install --no-cache --python "$root/.venv/bin/python" \
    --index https://download.pytorch.org/whl/cu124 --default-index https://pypi.org/simple \
    -r "$root/admin/environment-requirements.txt"
"$uv" --no-config pip check --python "$root/.venv/bin/python"
"$uv" --no-config pip freeze --python "$root/.venv/bin/python" > admin/environment-freeze.txt

gpu=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
printf '%s\n' "$gpu" > admin/gpu-uuid.txt
CUDA_VISIBLE_DEVICES="$gpu" "$root/.venv/bin/python" -B - <<'PY'
import json
import sys
import matplotlib
import numpy
import pandas
import reformer_pytorch
import sklearn
import torch

assert sys.version_info[:3] == (3, 11, 15), sys.version
assert torch.__version__ == '2.6.0+cu124' and torch.version.cuda == '12.4'
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
query = torch.ones((32, 32), device='cuda')
assert (query @ query)[0, 0].item() == 32
print(json.dumps(dict(python=sys.version.split()[0], torch=torch.__version__,
                      cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                      numpy=numpy.__version__, pandas=pandas.__version__,
                      sklearn=sklearn.__version__, matplotlib=matplotlib.__version__)))
PY
printf "ready %s\n" "$(date -Is)" > admin/environment.state
