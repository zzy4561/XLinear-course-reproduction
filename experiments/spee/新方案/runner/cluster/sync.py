"""Collect immutable results with a caller-provided SSH connection."""

import errno
import json
import os
from pathlib import Path, PurePosixPath
import stat
from tempfile import TemporaryDirectory

if __package__:
    from .merge import NODES, campaign, merge_spool, name, read_receipt, verify_files, workspace_root
else:
    from merge import NODES, campaign, merge_spool, name, read_receipt, verify_files, workspace_root


def read_file(sftp, remote):
    if not stat.S_ISREG(sftp.lstat(str(remote)).st_mode):
        raise ValueError(f'Expected regular remote file: {remote.name}')
    with sftp.open(str(remote), 'rb') as stream:
        return stream.read()


def list_directories(sftp, remote):
    try:
        entries = sftp.listdir_attr(str(remote))
    except OSError as error:
        if error.errno == errno.ENOENT:
            return []
        raise
    return sorted(name(entry.filename) for entry in entries
                  if stat.S_ISDIR(entry.st_mode) and not entry.filename.startswith('.'))


def pull_bundle(sftp, remote, node, task_id, destination, recorded):
    if destination.is_symlink():
        raise ValueError('Incoming spool attempt path is a symbolic link')
    existing = destination / 'receipt.json'
    if existing.is_symlink():
        raise ValueError('Incoming receipt is a symbolic link')
    if recorded and existing.is_file():
        read_receipt(existing.read_bytes(), node, task_id)
        return 'already-transferred'
    raw = read_file(sftp, remote / 'receipt.json')
    receipt = read_receipt(raw, node, task_id)
    if destination.exists():
        if not existing.is_file() or existing.read_bytes() != raw:
            raise ValueError('Remote attempt receipt differs from the existing raw copy')
        return 'already-transferred'
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.pull-', dir=destination.parent) as temporary:
        staging = Path(temporary) / 'bundle'
        staging.mkdir()
        for filename in receipt['files']:
            source = remote / filename
            if not stat.S_ISREG(sftp.lstat(str(source)).st_mode):
                raise ValueError(f'Expected regular remote spool file: {filename}')
            sftp.get(str(source), str(staging / filename))
        verify_files(staging, receipt['files'])
        (staging / 'receipt.json').write_bytes(raw)
        try:
            os.rename(staging, destination)
        except (FileExistsError, PermissionError):
            existing = destination / 'receipt.json'
            if destination.is_symlink() or not existing.is_file() or existing.read_bytes() != raw:
                raise
            return 'already-transferred'
    return 'transferred'


def pull_status(sftp, remote, node, incoming):
    try:
        raw = read_file(sftp, remote / 'status.json')
    except OSError as error:
        if error.errno == errno.ENOENT:
            return None
        raise
    status = json.loads(raw)
    if (not isinstance(status, dict) or status.get('node') != node
            or not isinstance(status.get('finished'), dict)):
        raise ValueError('Invalid worker status document')
    for task_id, attempt_id in status['finished'].items():
        name(task_id)
        name(attempt_id)
    with TemporaryDirectory(prefix='.status-', dir=incoming) as temporary:
        staging = Path(temporary) / 'status.json'
        staging.write_bytes(raw)
        os.replace(staging, incoming / 'status.json')
    return status


def sftp_pull(sftp, node, remote_workspace, local_workspace=campaign.WORKSPACE):
    """Download newly sealed spool attempts and retain exact remote receipts."""
    if node not in NODES:
        raise ValueError('Unknown cluster node')
    workspace = workspace_root(local_workspace)
    root = PurePosixPath(remote_workspace)
    if not root.is_absolute() or '..' in root.parts:
        raise ValueError('Remote workspace must be an absolute Linux path')
    remote = root / '新方案/results/cluster' / node
    incoming = workspace / '新方案/.cluster/incoming' / node
    incoming.mkdir(parents=True, exist_ok=True)
    errors = []
    status = None
    try:
        status = pull_status(sftp, remote, node, incoming)
    except (ValueError, OSError) as error:
        errors.append(dict(stage='status', reason=str(error)))
    transfers = []
    finished = status['finished'] if status else {}
    for task_id in list_directories(sftp, remote / 'spool'):
        try:
            recorded = finished.get(task_id)
            attempts = [recorded] if recorded else list_directories(sftp, remote / 'spool' / task_id)
        except (ValueError, OSError) as error:
            errors.append(dict(stage='list', task_id=task_id, reason=str(error)))
            continue
        for attempt_id in attempts:
            source = remote / 'spool' / task_id / attempt_id
            destination = incoming / 'spool' / task_id / attempt_id
            try:
                state = pull_bundle(sftp, source, node, task_id, destination, recorded == attempt_id)
            except (ValueError, OSError) as error:
                errors.append(dict(stage='download', task_id=task_id, attempt_id=attempt_id, reason=str(error)))
            else:
                transfers.append(dict(task_id=task_id, attempt_id=attempt_id, state=state))
    return dict(node=node, worker_status=status, transfers=transfers, errors=errors)


def sync(connection, node, remote_workspace, local_workspace=campaign.WORKSPACE):
    """Collect finished attempts and publish verified receipts with local result paths."""
    workspace = workspace_root(local_workspace)
    try:
        with connection.open_sftp() as sftp:
            outcome = sftp_pull(sftp, node, remote_workspace, workspace)
    except (OSError, EOFError) as error:
        outcome = dict(node=node, worker_status=None, transfers=[], errors=[dict(stage='download', reason=str(error))])
    spool = workspace / '新方案/.cluster/incoming' / node / 'spool'
    try:
        outcome['publications'] = merge_spool(node, spool, workspace, remote_workspace)
    except (ValueError, OSError) as error:
        outcome['publications'] = []
        outcome['errors'].append(dict(stage='publish', reason=str(error)))
    return outcome
