"""Deploy and supervise the isolated SPEE queues over authenticated SSH."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from getpass import getpass, GetPassWarning
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys
import time
import warnings

import paramiko


CLUSTER = Path(__file__).resolve().parent
PROJECT = CLUSTER.parents[1]
ROOTS = {}
RUN_NAME = ""
EVIDENCE = PROJECT / "results/cluster/control"


def remote_root(node):
    return PurePosixPath(ROOTS[node][3]) / RUN_NAME


def run(client, command, timeout=60, check=True):
    stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
    stdin.channel.shutdown_write()
    output = stdout.read().decode("utf-8", errors="replace")
    errors = stderr.read().decode("utf-8", errors="replace")
    code = stdout.channel.recv_exit_status()
    if code and check:
        raise RuntimeError(f"SSH command exited {code}: {(errors or output).strip()[-3200:]}")
    return code, output, errors


def quote(value):
    return shlex.quote(str(value))


def remote_bash(client, script, timeout=60, check=True):
    return run(client, "bash -c " + quote(script), timeout, check)


def put_small(client, remote, local):
    raw = local.read_bytes()
    if local.suffix == ".sh":
        raw = raw.replace(b"\r\n", b"\n")
    with client.open_sftp() as sftp:
        temporary = str(remote) + ".uploading"
        with sftp.file(temporary, "wb") as output:
            output.write(raw)
        sftp.chmod(temporary, 0o600)
        sftp.posix_rename(temporary, str(remote))


def content_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def install_workspace(client, node):
    root = remote_root(node)
    bundle = PROJECT / "results/cluster/bundle/workspace.tar.gz"
    digest = content_sha256(bundle)
    state = root / "admin/workspace.state"
    result = remote_bash(client, f"cat {quote(state)}", check=False)
    if result[0] == 0 and result[1].strip() == f"ready {digest}":
        return result[1].strip()
    remote_bash(client, f"umask 077; mkdir -p -- {quote(root / 'admin')}")
    archive = root / "admin/workspace.tar.gz"
    waiting = str(archive) + ".uploading"
    with client.open_sftp() as sftp:
        sftp.get_channel().settimeout(90)
        sftp.put(str(bundle), waiting, confirm=True)
    script = f"""set -euo pipefail
umask 077
cd {quote(root)}
exec 9>admin/workspace.lock
flock -n 9
printf '%s  %s\n' {quote(digest)} {quote(waiting)} | sha256sum -c
mv -- {quote(waiting)} {quote(archive)}
test ! -e workspace
staging=$(mktemp -d -- "$PWD/workspace-stage.XXXXXX")
tar --no-same-owner -xzf {quote(archive)} -C "$staging"
test -d "$staging/新方案/runner" && test -d "$staging/xian/work"
mv -T -- "$staging" workspace
printf 'ready %s\n' {quote(digest)} > admin/workspace.state.partial
mv -T -- admin/workspace.state.partial admin/workspace.state
cat admin/workspace.state
"""
    return remote_bash(client, script, timeout=300)[1].strip()


def sync_runner(client, node):
    root = remote_root(node)
    target = root / "workspace/新方案/runner"
    remote_bash(client, f"test -d {quote(target)} && mkdir -p -- {quote(target / 'cluster')}")
    files = sorted(
        [*CLUSTER.parent.glob("*.py"), *CLUSTER.glob("*.py"), *CLUSTER.glob("shards.json")],
        key=lambda item: item.relative_to(CLUSTER.parent).as_posix(),
    )
    identity = hashlib.sha256()
    for path in files:
        relative = path.relative_to(CLUSTER.parent).as_posix()
        identity.update(relative.encode("utf-8"))
        identity.update(bytes.fromhex(content_sha256(path)))
        put_small(client, target / relative, path)
    return identity.hexdigest()


def setup(client, node):
    root = remote_root(node)
    admin = root / "admin"
    remote_bash(client, f"umask 077; test -d {quote(root.parent)} && test -w {quote(root.parent)} && mkdir -p -- {quote(admin)}")
    put_small(client, admin / "bootstrap.sh", CLUSTER / "bootstrap.sh")
    put_small(client, admin / "environment-requirements.txt", CLUSTER / "environment-requirements.txt")
    script = f"""cd {quote(root)}
if grep -q '^ready ' admin/environment.state 2>/dev/null; then
    cat admin/environment.state
    exit
fi
if test -s admin/environment.pid && kill -0 "$(cat admin/environment.pid)" 2>/dev/null && \
   ps -p "$(cat admin/environment.pid)" -o args= | grep -Fq '{root.name}/admin/bootstrap.sh'; then
    printf 'existing environment worker %s\n' "$(cat admin/environment.pid)"
    exit
fi
if test -s admin/environment.log; then
    mv -- admin/environment.log "admin/environment-$(date +%Y%m%d-%H%M%S).log"
fi
nohup bash {quote(admin / 'bootstrap.sh')} {quote(root)} {quote(ROOTS[node][4])} \
    > admin/environment.log 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > admin/environment.pid
printf 'environment worker %s\n' "$pid"
"""
    return remote_bash(client, script)[1].strip()


def status(client, node):
    root = remote_root(node)
    script = f"""cd {quote(root)} || exit
for event in environment workspace worker; do
    if test -f "admin/$event.state"; then printf '%s ' "$event"; cat "admin/$event.state"; fi
    if test -f "admin/$event.pid"; then
        id=$(cat "admin/$event.pid")
        if test "$event" = worker; then
            if test "$(cat admin/worker.boot-id 2>/dev/null)" = "$(cat /proc/sys/kernel/random/boot_id)" &&
               ps -p "$id" -o args= 2>/dev/null | grep -Fq '{root.name}/admin/launch_worker.sh'; then
                printf 'worker pid=%s alive\n' "$id"
            fi
        elif ps -p "$id" -o stat= 2>/dev/null | grep -q '^[^Z]'; then
            printf '%s pid=%s alive\n' "$event" "$id"
        fi
    fi
done
if test -e admin/pause.requested; then printf 'pause requested\n'; fi
for log in admin/environment.log admin/worker.log; do
    if test -f "$log"; then printf '\n%s\n' "$log"; tail -n 9 "$log"; fi
done
if test -f admin/gpu-uuid.txt; then
    nvidia-smi -i "$(cat admin/gpu-uuid.txt)" \
        --query-gpu=name,memory.free,utilization.gpu --format=csv,noheader,nounits
fi
"""
    code, output, errors = remote_bash(client, script, check=False)
    return dict(code=code, stdout=output.strip(), stderr=errors.strip())


def progress(client, node):
    root = remote_root(node)
    command = fr"""{quote(root / '.venv/bin/python')} -B - {quote(root)} {quote(node)} <<'PY'
import json
from itertools import islice
from pathlib import Path
import re
import subprocess
import sys

host, node = Path(sys.argv[1]), sys.argv[2]
project = host / "workspace/新方案"
folder = project / "results/cluster" / node
status_path = folder / "status.json"
status = json.loads(status_path.read_text()) if status_path.is_file() else {{}}
current = status.get("current") or {{}}
task = current.get("task_id", "")
records, snapshots = [], []
if re.fullmatch(r"[a-zA-Z0-9._-]+", task) and task not in (".", ".."):
    runs = (project / "results/xlinear" / task if current["kind"] == "training"
            else folder / "work" / task)
    logs = sorted(runs.rglob("*.jsonl"), key=lambda item: item.stat().st_mtime)
    if logs:
        for line in logs[-1].read_bytes().splitlines(keepends=True):
            if line.endswith(b"\n"):
                data = json.loads(line)
                if data.get("event") not in ("start", "optimizer"):
                    records.append({{key: data[key] for key in ("event", "epoch", "updates", "epoch_batches_completed",
                                   "epoch_batches_total", "train_mse", "val_mse") if key in data}})
    snapshots = [dict(name=path.name, bytes=path.stat().st_size)
                 for path in runs.rglob("*.resume.pt") if path.is_file()]
accepted = list((host / "admin").glob("accepted-*"))
with (host / "admin/worker.log").open(encoding="utf-8") as worker_log:
    proof = [line.strip() for line in islice(worker_log, 128)
             if line.startswith(("Passed cuda", "Accepted four"))]
gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,utilization.gpu,power.draw",
     "--format=csv,noheader,nounits"], text=True).splitlines()
contexts = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid,used_gpu_memory",
     "--format=csv,noheader,nounits"], text=True).splitlines()
print(json.dumps(dict(state=status.get("state"), current=current, tasks=status.get("tasks"),
                      finished=len(status.get("finished", {{}})), failures=status.get("failures", {{}}),
                      accepted=bool(accepted), acceptance_checks=proof, latest=records[-1:] or [],
                      resume_snapshots=snapshots, gpu=gpu, compute_contexts=contexts), ensure_ascii=False))
PY
"""
    return json.loads(remote_bash(client, command)[1])


def launch(client, node):
    root = remote_root(node)
    current = status(client, node)
    if any(line.startswith("worker pid=") for line in current["stdout"].splitlines()):
        return dict(already_running=True, status=current)
    if not any(line.startswith("environment ready ") for line in current["stdout"].splitlines()):
        record("setup", node, setup(client, node))
        wait_for_environment(client, node)
    bundle = install_workspace(client, node)
    _, stored, _ = remote_bash(client, f"""cd {quote(root)}
if test -s admin/worker.revision; then
    cat admin/worker.revision
else
    for seal in admin/accepted-*; do
        if test -f "$seal"; then printf '%s\n' "${{seal##*-}}"; fi
    done
fi
""")
    revision = stored.strip()
    if revision and not re.fullmatch(r"[0-9a-f]{64}", revision):
        raise ValueError(f"Ambiguous remote runner revision on {node}")
    if not revision:
        revision = sync_runner(client, node)
    launcher = root / "admin/launch_worker.sh"
    put_small(client, launcher, CLUSTER / "launch_worker.sh")
    script = f"""set -euo pipefail
cd {quote(root)}
exec 8>admin/submission.lock
flock -n 8
if test -s admin/worker.pid &&
   test "$(cat admin/worker.boot-id)" = "$(cat /proc/sys/kernel/random/boot_id)" &&
   ps -p "$(cat admin/worker.pid)" -o args= | grep -Fq '{root.name}/admin/launch_worker.sh'; then
    printf 'worker %s already running\n' "$(cat admin/worker.pid)"
    exit
fi
if test -s admin/worker.log; then
    mv -- admin/worker.log "admin/worker-$(date +%Y%m%d-%H%M%S).log"
fi
if test -f admin/pause.requested; then
    mv -- admin/pause.requested "admin/pause-resumed-$(date +%Y%m%d-%H%M%S).log"
fi
cat /proc/sys/kernel/random/boot_id > admin/worker.boot-id
printf '%s\n' {quote(revision)} > admin/worker.revision
printf 'launching %s\n' "$(date -Is)" > admin/worker.state
nohup setsid bash {quote(launcher)} {quote(root)} {quote(node)} {quote(revision)} \
    > admin/worker.log 2>&1 < /dev/null 8>&- &
pid=$!
printf '%s\n' "$pid" > admin/worker.pid
printf 'worker %s dispatched\n' "$pid"
"""
    return dict(workspace=bundle, runner_sha256=revision, process=remote_bash(client, script)[1].strip())


def pause(client, node):
    root = remote_root(node)
    return remote_bash(client, f"""set -euo pipefail
cd {quote(root)}
exec 8>admin/submission.lock
flock -n 8
date -Is > admin/pause.requested
if ! test -s admin/worker.pid ||
   test "$(cat admin/worker.boot-id)" != "$(cat /proc/sys/kernel/random/boot_id)"; then
    printf 'no worker active in this boot\n'
    exit
fi
pid=$(cat admin/worker.pid)
if ! ps -p "$pid" -o args= | grep -Fq '{root.name}/admin/launch_worker.sh'; then
    printf 'no verified worker active\n'
    exit
fi
group=$(ps -p "$pid" -o pgid= | tr -d ' ')
test "$group" = "$pid"
kill -TERM -- "-$group"
printf 'pause sent to the verified SPEE worker group %s\n' "$group"
""")[1].strip()


def wait_for_environment(client, node):
    root = remote_root(node)
    script = f"cd {quote(root)} && cat admin/environment.state && tail -n 14 admin/environment.log"
    started = time.monotonic()
    while time.monotonic() - started < 3600:
        _, output, _ = remote_bash(client, script, check=False)
        if output.startswith("ready "):
            record("environment", node, output.strip())
            return
        if output.startswith("failed "):
            raise RuntimeError(f"Environment setup failed on {node}: {output.strip()}")
        time.sleep(12)
    raise RuntimeError(f"Environment setup still pending on {node}; the detached environment worker may be active")


def sync_once(client, node):
    from sync import sync

    return sync(client, node, remote_root(node) / "workspace", PROJECT.parent)


def worker_host_rebooted(client, node):
    root = remote_root(node)
    code, _, _ = remote_bash(client, f"""cd {quote(root)} &&
test -s admin/worker.boot-id &&
test ! -e admin/pause.requested &&
test "$(cat admin/worker.boot-id)" != "$(cat /proc/sys/kernel/random/boot_id)"
""", check=False)
    return code == 0


def monitor(node, password, interval):
    client = None
    previous = None
    next_progress = 0.
    try:
        while True:
            try:
                if client is None or not client.get_transport().is_active():
                    if client is not None:
                        client.close()
                    client = connect(node, password)
                result = sync_once(client, node)
                state = result.get("worker_status") or {}
                remote = status(client, node)
                finished = len(state.get("finished", {}))
                failures = len(state.get("failures", {}))
                rejected = [row for row in result["publications"] if row.get("state") == "rejected"]
                active = any(line.startswith("worker pid=") for line in remote["stdout"].splitlines())
                observed = dict(state=state.get("state"), current=state.get("current"), tasks=state.get("tasks"),
                                finished=finished, failures=failures, active=active,
                                transfer_count=len(result["transfers"]), rejected=rejected, errors=result["errors"])
                if observed != previous:
                    record("monitor", node, observed)
                    previous = observed
                if active and time.monotonic() >= next_progress:
                    try:
                        detail = progress(client, node)
                    except (RuntimeError, ValueError, OSError, EOFError, paramiko.SSHException) as error:
                        record("progress-error", node, dict(error=type(error).__name__, detail=str(error)), emit=False)
                    else:
                        record("progress", node, detail, emit=False)
                    next_progress = time.monotonic() + 180
                if state.get("state") in ("complete", "needs-retry") and not active:
                    return observed
                if not active and "pause requested" in remote["stdout"].splitlines():
                    return dict(observed, state="paused")
                if not active and any(line.startswith("worker failed ") for line in remote["stdout"].splitlines()):
                    record("status", node, remote)
                    return observed
                if not active and worker_host_rebooted(client, node):
                    record("reboot-resume", node, launch(client, node))
            except (OSError, EOFError, paramiko.SSHException) as exc:
                if client is not None:
                    client.close()
                    client = None
                record("connection", node, dict(error=type(exc).__name__, detail=str(exc)))
            time.sleep(interval)
    finally:
        if client is not None:
            client.close()


def connect(node, password):
    host, port, user, _, _ = ROOTS[node]
    client = paramiko.SSHClient()
    client.load_system_host_keys()
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(host, port=port, username=user, password=password, allow_agent=False,
                       look_for_keys=False, timeout=10, banner_timeout=10, auth_timeout=15)
        client.get_transport().set_keepalive(30)
    except BaseException:
        client.close()
        raise
    return client


def record(action, node, details, *, emit=True):
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    document = dict(action=action, node=node, time=datetime.now(timezone.utc).isoformat(), details=details)
    target = EVIDENCE / f"{node}-{action}.json"
    temporary = target.with_suffix(".partial")
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(target)
    if emit:
        print(json.dumps(document, ensure_ascii=False), flush=True)


def task(node, password, action, interval):
    if action == "monitor":
        return monitor(node, password, interval)
    with connect(node, password) as client:
        if action == "setup":
            result = setup(client, node)
        elif action == "stage":
            result = dict(workspace=install_workspace(client, node),
                          runner_sha256=sync_runner(client, node), status=status(client, node))
        elif action in ("start", "run"):
            result = launch(client, node)
        elif action == "pause":
            result = pause(client, node)
        elif action == "sync":
            result = sync_once(client, node)
        elif action == "progress":
            result = progress(client, node)
        else:
            result = status(client, node)
    record(action, node, result)
    if action == "run":
        return monitor(node, password, interval)


def verify_delivery():
    python = sys.executable
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1",
                   "MPLCONFIGDIR": str(PROJECT / "results/cluster/control/mpl")}
    return subprocess.run([str(python), "-B", "-X", "utf8", str(CLUSTER.parent / "verify_delivery.py"),
                           "--refresh", "--require-complete"], cwd=PROJECT, env=environment,
                          check=False).returncode


def read_config(path):
    config = json.loads(path.read_text(encoding="utf-8"))
    run_name, nodes = config["run_name"], config["nodes"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", run_name):
        raise ValueError("run_name must be a single safe directory name")
    if set(nodes) != {"edge-a", "edge-b", "backup"}:
        raise ValueError("Configuration must name edge-a, edge-b, and backup")
    roots = {}
    fields = ("host", "port", "user", "workspace_parent", "python")
    for node, value in nodes.items():
        if set(value) != set(fields):
            raise ValueError(f"Invalid configuration keys for {node}")
        host, port, user, parent, python = (value[key] for key in fields)
        paths = [PurePosixPath(item) for item in (parent, python)]
        if (not host or not user or type(port) is not int or not 1 <= port <= 65535
                or any(not path.is_absolute() or ".." in path.parts for path in paths)):
            raise ValueError(f"Invalid SSH host, port, user, or absolute paths for {node}")
        roots[node] = (host, port, user, parent, python)
    return roots, run_name


def read_password(node, stdin):
    if not stdin:
        return getpass(f"{node} SSH password (hidden): ")
    password = sys.stdin.readline()
    if not password:
        raise ValueError(f"Missing SSH password on stdin for {node}")
    return password.rstrip("\r\n")


def main():
    global ROOTS, RUN_NAME
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("setup", "stage", "status", "progress", "start", "pause", "sync", "monitor", "run"))
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--password-stdin", action="store_true")
    parser.add_argument("--nodes", nargs="+")
    parser.add_argument("--interval", type=int, default=45)
    args = parser.parse_args()
    ROOTS, RUN_NAME = read_config(args.config)
    args.nodes = args.nodes or list(ROOTS)
    if any(node not in ROOTS for node in args.nodes):
        parser.error("Unknown node in --nodes")
    if args.interval < 10 or len(set(args.nodes)) != len(args.nodes):
        parser.error("Use unique nodes and a monitoring interval of at least 10 seconds.")
    logging.getLogger("paramiko").setLevel(logging.CRITICAL)
    warnings.filterwarnings("error", category=GetPassWarning)
    with ThreadPoolExecutor(max_workers=len(args.nodes)) as executor:
        jobs = {node: executor.submit(task, node, read_password(node, args.password_stdin),
                                      args.action, args.interval)
                for node in args.nodes}
        failures = []
        for node, job in jobs.items():
            try:
                job.result()
            except Exception as exc:
                record(args.action, node, dict(error=type(exc).__name__, detail=str(exc)))
                failures.append(node)
    if failures:
        raise SystemExit("Needs attention: " + ", ".join(failures))
    if args.action in ("run", "monitor") and set(args.nodes) == set(ROOTS):
        raise SystemExit(verify_delivery())


if __name__ == "__main__":
    main()
