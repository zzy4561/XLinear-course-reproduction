"""Compare benchmark receipts and estimate a frozen campaign's remaining work."""

import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import median
import sys
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent
SUITE = json.loads((HERE / 'suite.json').read_text(encoding='utf-8'))
WORKLOADS = {item['id']: item for item in SUITE['workloads']}
RANGES = {
    'same-configuration': (0.82, 1.28), 'related-on-card': (0.57, 1.85),
    'transferred-between-cards': (0.38, 2.5),
}
PROFILES = {'figure1', 'figure4', 'figure8'}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def gpu_name(value):
    if not value:
        return 'unidentified historical GPU'
    return value.removeprefix('NVIDIA GeForce ').removeprefix('NVIDIA ')


def family_for_training(case):
    dataset, mode = case['dataset'], case['mode'].lower()
    if dataset in ('electricity', 'traffic'):
        return f'{dataset}-{mode}'
    if dataset == 'pems07':
        return 'pems07-ms'
    if dataset.startswith('pems'):
        return 'pems-ms'
    if dataset in ('409215', '425012', 'crop', 'gtd_n', 'gtd_s', 'de'):
        return 'realworld-ms'
    if case['lookback'] > 96 and mode == 'm':
        return 'long-m'
    return f'light-{mode}'


def family_for_external(job):
    if job['group'] in PROFILES:
        return 'training-profile'
    area = ('pems' if job['dataset'].startswith('pems') else
            'wide' if job['dataset'] in ('electricity', 'traffic') else 'light')
    model = job['model'].lower()
    if model in ('dlinear', 'rlinear'):
        return 'linear-light'
    return f'{model}-{area}'


@lru_cache(maxsize=None)
def data_length(path):
    if path.suffix == '.npz':
        with ZipFile(path) as package, package.open('data.npy') as stream:
            signature = stream.read(8)
            if signature[:6] != b'\x93NUMPY':
                raise ValueError(f'Invalid PEMS array header for {path.name}')
            size = int.from_bytes(stream.read(2 if signature[6] == 1 else 4), 'little')
            return ast.literal_eval(stream.read(size).decode('latin1').strip())['shape'][0]
    with path.open('rb') as stream:
        breaks, last = 0, b''
        while block := stream.read(1024 * 1024):
            breaks += block.count(b'\n')
            last = block[-1:]
    return breaks + int(last not in (b'\n', b'')) - 1


def train_batches(setup, workspace):
    args = setup['args']
    kind = args['data']
    if kind.lower().startswith('etth'):
        train = 12 * 30 * 24
    elif kind.lower().startswith('ettm'):
        train = 12 * 30 * 24 * 4
    else:
        length = data_length(workspace / setup['data_path'])
        train = int(length * (0.6 if kind == 'PEMS' else 0.7))
    return (train - setup['lookback'] - setup['horizon'] + 1) // args['batch_size']


def geometry(job):
    return (job['dataset'], job['mode'], job['lookback'], job['horizon'], job['model'], job['batch'])


def training_work(job):
    window = (job['lookback'] + job['horizon']) / 192
    return job['batches'] * (job['batch'] / 32)**0.72 * window**0.4 * (job['channels'] / 7)**0.55


def distance(job, sample):
    return (4 * (job['dataset'] != sample['dataset']) + 3 * (job['mode'] != sample['mode'])
            + 3 * (job['model'] != sample['model'])
            + abs(math.log2(job['lookback'] / sample['lookback']))
            + abs(math.log2(job['horizon'] / sample['horizon']))
            + abs(math.log2(job['batch'] / sample['batch'])))


def sample(job, start, result, *, historical=False):
    if not positive(result.get('seconds')) or not positive(result.get('epochs')):
        return None
    if start.get('device') == 'cpu' or result.get('device') == 'cpu':
        return None
    epochs = result['epochs']
    return dict(job, gpu=gpu_name(start.get('hardware') or result.get('hardware')),
                seconds_per_epoch=result['seconds'] / epochs, observed_epochs=epochs, historical=historical)


def relative_card_speed(source, target, preferred_ratio):
    if source == target:
        return 1.0
    if {source, target} == {'RTX 3070', 'RTX 4090'}:
        return preferred_ratio if target == 'RTX 3070' else 1 / preferred_ratio
    return 0.70 if target == 'RTX 3070' else 0.70 / preferred_ratio


def predict(job, samples, gpu, preferred_ratio):
    pool = [row for row in samples if row['family'] == job['family']]
    same = [row for row in pool if row['gpu'] == gpu and not row['historical'] and geometry(row) == geometry(job)]
    on_card = [row for row in pool if row['gpu'] == gpu]
    candidates = same or on_card or pool
    if not candidates:
        return None
    estimate_type = 'same-configuration' if same else 'related-on-card' if on_card else 'transferred-between-cards'
    nearest = sorted(candidates, key=lambda row: (distance(job, row), row['historical']))[:5]
    if same:
        nearest = same
    work = training_work(job)
    per_epoch = median(row['seconds_per_epoch'] * work / training_work(row)
                       * relative_card_speed(row['gpu'], gpu, preferred_ratio) for row in nearest)
    if (job['dataset'], job['mode']) == ('traffic', 'M') and not same:
        per_epoch = max(per_epoch, median(row['seconds_per_epoch']
                        * relative_card_speed(row['gpu'], gpu, preferred_ratio) for row in nearest) * 0.65)
    cap = job['epochs']
    if job.get('protocol') == 'controlled':
        expected_epochs = lower_epochs = cap
    else:
        expected_epochs = min(cap, max(cap * 0.45, median(row['observed_epochs'] for row in nearest)))
        lower_epochs = max(cap * 0.25, min(expected_epochs, min(row['observed_epochs'] for row in nearest)))
    low, high = RANGES[estimate_type]
    return dict(low=per_epoch * lower_epochs * low + 4, typical=per_epoch * expected_epochs + 7,
                high=per_epoch * cap * high + 12, epoch_wall=per_epoch, samples=len(nearest), source=estimate_type)


def coverage_job(cluster, case, setup):
    return dict(case, kind='training', family=family_for_training(case), batch=setup['args']['batch_size'],
                batches=train_batches(setup, cluster.campaign.WORKSPACE), channels=setup['args']['enc_in'],
                epochs=setup['args']['train_epochs'])


def external_job(cluster, task, scenarios):
    setup = min((row for row in scenarios.values() if row['dataset'] == task['dataset']),
                key=lambda row: (row['mode'] != task['mode'], row['horizon'] != task['horizon'],
                                 row['lookback'] != task['lookback'],
                                 row['item'] != 'Table 2' if task['group'] == 'table2' else False))
    args = setup['args']
    batch = task['batch'] or args['batch_size']
    shape = dict(setup, args=dict(args, batch_size=batch), lookback=task['lookback'], horizon=task['horizon'])
    return dict(task, kind='profile' if task['group'] in PROFILES else 'external', family=family_for_external(task),
                batch=batch, channels=args['enc_in'], epochs=args['train_epochs'],
                batches=train_batches(shape, cluster.campaign.WORKSPACE))


def valid_external(task, inventory, provenance, fingerprints):
    key = (task['group'], task['dataset'], task['model'], task['lookback'], task['horizon'])
    for row in inventory.get(key, ()):
        record, predictions = row['record'], row.get('predictions')
        if (record.get('features') == task['mode'] and provenance(record, task['group'])
                and record.get('data_sha256') in fingerprints[task['dataset']]
                and (task['batch'] is None or record['effective_config']['batch_size'] == task['batch'])
                and (not task['prediction_indices'] or predictions and
                     set(task['prediction_indices']).issubset(predictions['test_indices']))):
            return record
    return None


def matching_probe(job, probes):
    candidates = [(name, probe) for name, probe in probes.items()
                  if probe['family'] == job['family'] and probe['kind'] == job['kind']]
    if not candidates:
        return None
    if job['kind'] == 'profile':
        return candidates[0][0]
    return min(candidates, key=lambda item: distance(job, item[1]))[0]


def snapshot():
    sys.path.insert(0, str(HERE.parent / 'cluster'))
    import shards as cluster
    from plot_paper_tables import external_provenance

    campaign = cluster.campaign
    manifest = campaign.load_manifest()
    plan = cluster.read()
    scenarios = manifest['scenarios']
    jobs = {case['case_id']: coverage_job(cluster, case, scenarios[case['scenario_id']])
            for case in manifest['cases']}
    external_specs = {task['task_id']: task for node in plan['nodes'].values() for task in node['external']}
    external = {key: external_job(cluster, task, scenarios) for key, task in external_specs.items()}
    fingerprints = defaultdict(set)
    for setup in scenarios.values():
        fingerprints[setup['dataset']].add(setup['data_sha256'])
    samples, results = [], {}
    for key, job in jobs.items():
        result = campaign.case_status(job)
        if result['state'] in campaign.FINISHED:
            results[key] = result['result']
            point = sample(job, result['start'], result['result'], historical=result['state'] == 'reused')
            if point:
                samples.append(point)
    inventory, _, _ = cluster.external_audit.inventory(cluster.EXTERNAL_ROOTS, 2025)
    for key, job in external.items():
        result = valid_external(external_specs[key], inventory, external_provenance, fingerprints)
        if result:
            results[key] = result
            config = result.get('effective_config') or {}
            updated = result.get('updates', 0)
            sample_job = dict(job, batch=config.get('batch_size', job['batch']),
                              batches=updated // result['epochs'] if updated and result.get('epochs') else job['batches'])
            point = sample(sample_job, result, result)
            if point:
                samples.append(point)
    for (group, dataset, model, lookback, horizon), entries in inventory.items():
        key = cluster.external_id(group, model, dataset, lookback, horizon)
        if key in results or group in PROFILES or dataset not in fingerprints:
            continue
        for entry in entries:
            row = entry['record']
            if row.get('data_sha256') not in fingerprints[dataset] or not external_provenance(row, group):
                continue
            job = external_job(cluster, dict(group=group, dataset=dataset, model=model, lookback=lookback,
                               horizon=horizon, mode=row['features'], batch=row['effective_config']['batch_size']), scenarios)
            if point := sample(job, row, row, historical=True):
                samples.append(point)
                break
    groups_by_card = defaultdict(dict)
    for row in samples:
        if row['kind'] == 'training':
            groups_by_card[geometry(row)].setdefault(row['gpu'], []).append(row['seconds_per_epoch'])
    contrasts = [median(cards['RTX 3070']) / median(cards['RTX 4090']) for cards in groups_by_card.values()
                 if {'RTX 3070', 'RTX 4090'} <= set(cards)]
    ratio = min(4.0, max(1.0, median(contrasts))) if contrasts else 2.0
    node_gpus = {name: gpu_name(node['gpu']) for name, node in plan['nodes'].items()}
    probes = {}
    for key, item in WORKLOADS.items():
        if item['kind'] == 'training':
            probes[key] = jobs[item['case_id']]
        elif item['kind'] == 'external':
            probes[key] = external[item['task_id']]
        else:
            probes[key] = item
    comparison = {}
    for key, probe in probes.items():
        entry = {}
        if probe['kind'] in ('training', 'external'):
            for gpu in sorted(set(node_gpus.values())):
                if value := predict(probe, samples, gpu, ratio):
                    entry[gpu] = dict(metric='seconds_per_epoch', seconds=value['epoch_wall'],
                                      source=value['source'], samples=value['samples'])
        elif probe['kind'] == 'profile':
            receipt = read_optional(campaign.PROJECT / 'results/profiles' / f'{probe["task_id"]}.json')
            if positive(receipt.get('training_ms_per_iter')):
                entry[gpu_name(receipt.get('device'))] = dict(metric='seconds_per_iteration', source='measured',
                     seconds=receipt['training_ms_per_iter']/1000, samples=receipt.get('iterations'))
        elif probe['kind'] == 'latency':
            receipt = read_optional(campaign.PROJECT / 'results/profiles/do425012-inference.json')
            latency = receipt.get('median_ms', {})
            if isinstance(latency, dict) and positive(latency.get('spee')):
                entry[gpu_name(receipt.get('hardware'))] = dict(metric='seconds_per_inference', source='measured',
                     seconds=latency['spee']/1000)
        comparison[key] = entry
    groups = defaultdict(lambda: dict(pending=0, estimated=0, wall=dict.fromkeys(('low','typical','high'), 0.0),
                                      reference_quality=Counter()))
    for node, shard in plan['nodes'].items():
        profiles = []
        for row in shard['profiles']:
            path = cluster.profile_spee.receipt_path(row)
            setup = cluster.profile_spee.setup_for(row, manifest)
            expected = dict(row, recipe_sha256=setup['recipe_sha256'], data_sha256=setup['data_sha256'],
                            model_sha256=campaign.current_model_digest(), performance_scope=cluster.profile_spee.SCOPE)
            if cluster.profile_spee.valid_receipt(path, expected):
                results[path.stem] = True
            profiles.append((path.stem, dict(kind='profile', family='training-profile')))
        scoped = [(key, jobs[key]) for key in shard['training']]
        scoped += [(task['task_id'], external[task['task_id']]) for task in shard['external']]
        scoped += profiles
        for key, job in scoped:
            if key in results:
                continue
            kind = job['kind']
            probe = matching_probe(job, probes)
            group = groups[node, kind, job['family'], probe]
            group['pending'] += 1
            if kind != 'profile' and (value := predict(job, samples, node_gpus[node], ratio)):
                group['estimated'] += 1
                group['reference_quality'][value['source']] += 1
                for band in group['wall']:
                    group['wall'][band] += value[band]
            elif kind == 'profile':
                measured = comparison.get(probe, {}).get(node_gpus[node], {})
                if positive(measured.get('seconds')):
                    group['estimated'] += 1
                    group['reference_quality']['related-on-card'] += 1
                    per_case = measured['seconds'] * 110 + 7
                    for band, multiplier in (('low', 0.45), ('typical', 1.0), ('high', 3.0)):
                        group['wall'][band] += per_case * multiplier
    missing_unassigned = set(jobs) - set(results) - {key for node in plan['nodes'].values() for key in node['training']}
    planned = sum(sum(len(node[field]) for field in ('training','external','profiles')) for node in plan['nodes'].values())
    return dict(schema=1, suite_id=SUITE['suite_id'], captured_at=datetime.now(timezone.utc).isoformat(),
                planned=planned, unassigned_pending_training=len(missing_unassigned),
                campaign_sha256=plan['campaign_sha256'], node_gpus=node_gpus,
                between_card_reference=dict(rtx4090_over_rtx3070=ratio, exact_geometry_overlaps=len(contrasts)),
                comparison=comparison, groups=[dict(row, node=node, kind=kind, family=family, probe=probe)
                                              for (node, kind, family, probe), row in sorted(groups.items())])


def read_optional(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}


def read_benchmark(path):
    raw = path.read_text(encoding='utf-8-sig')
    try:
        document = json.loads(raw)
    except json.JSONDecodeError:
        documents = []
        lines = raw.splitlines(keepends=True)
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                documents.append(json.loads(line))
            except json.JSONDecodeError:
                # A producer may still be appending its final JSONL event.
                if index != len(lines) - 1 or line.endswith(('\n', '\r')):
                    raise
    else:
        documents = document if isinstance(document, list) else [document]
    rows = defaultdict(list)
    for document in documents:
        if not isinstance(document, dict):
            raise ValueError(f'{path.name}: benchmark record must be an object')
        if document.get('suite_id', SUITE['suite_id']) != SUITE['suite_id']:
            raise ValueError(f'{path.name}: benchmark suite ID differs')
        for record in document.get('workloads', [document]):
            probe = WORKLOADS.get(record.get('id', record.get('probe_id')))
            if not probe:
                continue
            expected = probe.get('case_id', probe.get('task_id'))
            observed = record.get('case_id', record.get('task_id'))
            variants = {expected}
            if 'case_id' in probe:
                variants.add(expected.replace('-spee-s2025', '-original-s2025'))
            if observed is not None and observed not in variants:
                raise ValueError(f'{path.name}: workload identity differs for {probe["id"]}')
            fallback_gpu = document.get('hardware', document.get('gpu_name'))
            if isinstance(fallback_gpu, dict):
                fallback_gpu = fallback_gpu.get('name')
            hardware = record.get('hardware') or record.get('gpu_name') or fallback_gpu
            if isinstance(hardware, dict):
                hardware = hardware.get('name')
            uuid = record.get('gpu_uuid') or document.get('gpu_uuid')
            rows[probe['id']].append(dict(record, normalized_gpu=gpu_name(hardware), normalized_uuid=uuid))
    return rows


def time_record(record, kind):
    if record.get('fit') is not True and record.get('status') not in ('complete', 'ok', 'passed'):
        return None
    if record.get('fit') is False or record.get('status') in ('failure', 'error', 'oom', 'unsupported'):
        return None
    if kind in ('training', 'external'):
        wall = record.get('wall_seconds_per_epoch')
        if not positive(wall):
            duration, batches = record.get('train_seconds_per_step'), record.get('train_batches')
            if not positive(duration) or not positive(batches):
                return None
            val = record.get('val_batches', 0)
            val_time = record.get('val_seconds_per_step')
            if kind == 'training' and (not positive(val) or not positive(val_time)):
                return None
            wall = duration * batches + (val * val_time if positive(val) and positive(val_time) else 0)
            resume = record.get('resume_checkpoint_seconds')
            if positive(resume):
                wall += resume
        gpu = record.get('gpu_seconds_per_epoch')
        gpu_steps = record.get('train_gpu_seconds_per_step', record.get('gpu_seconds_per_step'))
        train_batches_ = record.get('train_batches')
        train_gpu = gpu_steps * train_batches_ if positive(gpu_steps) and positive(train_batches_) else None
        setup = record.get('estimated_fixed_wall_seconds')
        if not positive(setup):
            index_times = record.get('index_seconds') or {}
            test_batches, test_step = record.get('test_batches'), record.get('test_seconds_per_step')
            test_wall = test_batches * test_step if positive(test_batches) and positive(test_step) else 0
            additive = (record.get('checkpoint_seconds'), record.get('data_load_seconds'),
                        record.get('startup_seconds'), test_wall,
                        *index_times.values()) if isinstance(index_times, dict) else ()
            setup = sum(value for value in additive if positive(value))
        return dict(wall=wall, full_gpu=gpu if positive(gpu) else None, train_gpu=train_gpu,
                    fixed=setup if positive(setup) else None, protocol_match=record.get('protocol_match'),
                    observed_wall=record.get('wall_seconds'), peak_reserved=record.get('peak_reserved_gib'),
                    peak_allocated=record.get('peak_allocated_gib'))
    if kind == 'profile':
        val = record.get('seconds_per_iteration', record.get('train_seconds_per_step'))
        if not positive(val) and positive(record.get('training_ms_per_iter')):
            val = record['training_ms_per_iter']/1000
    else:
        val = record.get('seconds_per_inference')
        if not positive(val) and positive(record.get('latency_ms')):
            val = record['latency_ms']/1000
    return dict(wall=val, full_gpu=None, train_gpu=None, fixed=None,
                protocol_match=record.get('protocol_match'), observed_wall=record.get('wall_seconds'),
                peak_reserved=record.get('peak_reserved_gib'), peak_allocated=record.get('peak_allocated_gib')) if positive(val) else None


def add(reference, value, scale=1.0):
    for band in reference:
        reference[band] += value[band] * scale


def empty_wall():
    return dict.fromkeys(('low', 'typical', 'high'), 0.0)


def compare(reference, benchmark=None, explicit=()):
    wall_by_node = defaultdict(empty_wall)
    unestimated = Counter()
    pending = sum(group['pending'] for group in reference['groups'])
    if pending > reference['planned']:
        raise ValueError('Remaining task count exceeds the frozen scope')
    groups = reference['groups']
    for group in groups:
        add(wall_by_node[group['node']], group['wall'])
        unestimated[group['node']] += group['pending'] - group['estimated']
    report = dict(captured_at=reference['captured_at'], planned=reference['planned'],
                  pending=pending, finished=reference['planned'] - pending,
                  pending_by_kind=dict(Counter({kind: sum(g['pending'] for g in groups if g['kind'] == kind)
                                                for kind in ('training','external','profile')})),
                  current_fleet=dict(nodes={node: dict(gpu=gpu, wall_seconds=wall_by_node[node],
                                      pending=sum(g['pending'] for g in groups if g['node'] == node),
                                      unestimated=unestimated[node]) for node,gpu in reference['node_gpus'].items()},
                                     wall_seconds={band: max(row[band] for row in wall_by_node.values())
                                                   for band in empty_wall()},
                                     complete_estimate=not any(unestimated.values()) and not reference['unassigned_pending_training']),
                  unassigned_pending_training=reference['unassigned_pending_training'],
                  between_card_reference=reference['between_card_reference'], reference_probes=reference['comparison'])
    if benchmark is None:
        return report
    comparison = {probe: dict(values) for probe, values in reference['comparison'].items()}
    provided = defaultdict(list)
    for path in explicit:
        for probe, records in read_benchmark(path).items():
            for row in records:
                if (value := time_record(row, WORKLOADS[probe]['kind'])) and row['normalized_gpu'] != 'unidentified historical GPU':
                    provided[probe, row['normalized_gpu']].append(value)
    for (probe, gpu), records in provided.items():
        comparison[probe][gpu] = dict(seconds=median(value['wall'] for value in records), source='portable-benchmark',
                                     samples=len(records), protocol_match=all(value['protocol_match'] for value in records))
    candidate_gpu = {row['normalized_gpu'] for records in benchmark.values() for row in records
                     if row['normalized_gpu'] != 'unidentified historical GPU'}
    identifiers = {row['normalized_uuid'] for records in benchmark.values() for row in records
                   if row.get('normalized_uuid')}
    if len(candidate_gpu) > 1 or len(identifiers) > 1:
        raise ValueError('Use one candidate device per estimate; benchmark contains multiple GPU names')
    selected, unusable = {}, {}
    for probe, rows in benchmark.items():
        records = [value for row in rows if (value := time_record(row, WORKLOADS[probe]['kind']))]
        if not records:
            unusable[probe] = sorted({row.get('status', row.get('event', 'missing-status')) for row in rows})
            continue
        selected[probe] = {field: median(seq) if (seq := [item[field] for item in records if positive(item[field])]) else None
                           for field in ('wall', 'full_gpu', 'train_gpu', 'fixed', 'observed_wall')}
        for field in ('peak_allocated', 'peak_reserved'):
            selected[probe][field] = max((record[field] for record in records if positive(record[field])), default=None)
        selected[probe]['protocol_match'] = all(item['protocol_match'] is True for item in records)
    local_wall, missing, mismatched, covered = empty_wall(), Counter(), Counter(), 0
    gpu_only, gpu_tasks, train_gpu_only, train_gpu_tasks = 0.0, 0, 0.0, 0
    per_probe_speed = {}
    for probe, value in selected.items():
        per_probe_speed[probe] = dict(candidate_seconds=value['wall'],
            observed_probe_wall_seconds=value['observed_wall'],
            peak_allocated_gib=value['peak_allocated'], peak_reserved_gib=value['peak_reserved'],
            references={gpu: dict(speedup=values['seconds']/value['wall'], source=values['source'])
                        for gpu, values in comparison[probe].items()}, protocol_match=value['protocol_match'])
    for group in groups:
        probe = group['probe']
        node_gpu = reference['node_gpus'][group['node']]
        base = comparison.get(probe, {}).get(node_gpu, {})
        value = selected.get(probe)
        if value is None or not positive(base.get('seconds')) or not group['estimated']:
            missing[group['family']] += group['pending']
            continue
        if group['pending'] > group['estimated']:
            missing[group['family']] += group['pending'] - group['estimated']
        if not value['protocol_match']:
            mismatched[group['family']] += group['estimated']
        covered += group['estimated']
        # Estimate tail sensitivity for translating short-run throughput to the full queue.
        scale = value['wall'] / base['seconds']
        add(local_wall, dict(low=group['wall']['low'] * 0.85, typical=group['wall']['typical'],
                             high=group['wall']['high'] * 1.35), scale)
        if value['fixed'] is not None:
            for band in local_wall:
                local_wall[band] += value['fixed'] * group['estimated']
        if value['full_gpu'] is not None:
            gpu_only += group['wall']['typical'] / base['seconds'] * value['full_gpu']
            gpu_tasks += group['estimated']
        if value['train_gpu'] is not None:
            train_gpu_only += group['wall']['typical'] / base['seconds'] * value['train_gpu']
            train_gpu_tasks += group['estimated']
    whole = not any(missing.values()) and not reference['unassigned_pending_training']
    old_wall = report['current_fleet']['wall_seconds']['typical']
    report['candidate'] = dict(gpu=next(iter(candidate_gpu), None), probes_measured=len(selected),
                               per_probe=per_probe_speed, unusable_benchmarks=unusable, pending_estimated=covered,
                               missing_pending_by_family=dict(missing), protocol_proxy_pending_by_family=dict(mismatched),
                               complete_estimate=whole, scope_protocol_verified=whole and not mismatched,
                               whole_queue_wall_seconds=local_wall if whole else None,
                               measured_subset_wall_seconds=local_wall,
                               whole_queue_gpu_event_seconds=gpu_only if whole and gpu_tasks == covered else None,
                               gpu_event_covered_tasks=gpu_tasks, projected_gpu_train_phase_seconds=train_gpu_only
                               if train_gpu_tasks else None, gpu_train_phase_covered_tasks=train_gpu_tasks,
                               whole_queue_speedup_vs_current_fleet=old_wall/local_wall['typical']
                               if whole and report['current_fleet']['complete_estimate'] and positive(local_wall['typical']) else None)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, help='Read a portable aggregate from a verified campaign workspace')
    parser.add_argument('--export-snapshot', type=Path, help='Save a fresh aggregate of current reference and remaining work')
    parser.add_argument('--benchmark', type=Path, nargs='+', help='Candidate result file(s) for one device, JSON or JSONL')
    parser.add_argument('--reference-benchmark', type=Path, action='append', default=[],
                        help='Optional same-suite benchmark from a reference card')
    args = parser.parse_args()
    if args.snapshot and args.export_snapshot:
        parser.error('--snapshot and --export-snapshot are mutually exclusive')
    reference = read_optional(args.snapshot) if args.snapshot else snapshot()
    if reference.get('schema') != 1 or reference.get('suite_id') != SUITE['suite_id']:
        parser.error('Invalid portable reference snapshot')
    if args.export_snapshot:
        args.export_snapshot.write_text(json.dumps(reference, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    records = defaultdict(list) if args.benchmark else None
    for path in args.benchmark or ():
        for key, rows in read_benchmark(path).items():
            records[key].extend(rows)
    report = compare(reference, records, args.reference_benchmark)
    report['method'] = dict(unit='seconds', current_fleet='Slowest shard after fitting verified receipts by workload family',
                            candidate='One device running remaining tasks sequentially',
                            uncertainty='Sensitivity envelope for reference transfer, epoch counts and short probes',
                            timing='Wall includes host and device work. Device-event projections measure stream elapsed time by phase.',
                            scope='Validated delivery receipts determine pending counts. Active jobs without a terminal receipt count at full estimated work.')
    print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
