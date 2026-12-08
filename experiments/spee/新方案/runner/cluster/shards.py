"""Freeze and check the three-GPU campaign assignment."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys


DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent))
import campaign
import profile_spee
from plot_paper_tables import external_provenance

sys.path.insert(0, str(campaign.WORK / 'dl-full-baselines'))
import summarize_external as external_audit


SHARDS = DIRECTORY / 'shards.json'
NODES = {'edge-a': ('RTX 3070', 1.0), 'edge-b': ('RTX 3070', 1.0), 'backup': ('RTX 4090', 2.5)}
EXTERNAL_PROFILES = {'figure1', 'figure4', 'figure8'}
EXTERNAL_ROOTS = (campaign.WORK / 'dl-full-results/externals', campaign.PROJECT / 'results/external')
EXTERNAL_COUNTS = dict(table2=28, table3=60, table5=32, figure1=28, figure4=8,
                       figure8=35, **{'figure4-accuracy': 8, 'figure3': 5, 'figure5': 2})
FIGURE5_INDICES = [2240, 4160]


def external_id(group, model, dataset, lookback, horizon):
    return f'{group}-{model}-{dataset}-l{lookback}-h{horizon}-s2025'


def external_rows():
    completed, failures, _ = external_audit.inventory(EXTERNAL_ROOTS, 2025)
    references = external_audit.read_references(campaign.WORK / 'dl-full-audit/published_scores.tsv')
    rows = list(external_audit.make_tests(references, completed, failures))
    rows = [row for row in rows if row['status'] != 'reference_only']
    rows += list(external_audit.make_profiles(completed, failures))
    rows += list(external_audit.make_figure_accuracy(completed, failures))
    rows += list(external_audit.make_examples(completed, failures))
    actual = Counter(row['group'] for row in rows)
    if actual != EXTERNAL_COUNTS:
        raise ValueError(f'External stage inventory differs from the frozen scope: {actual}')
    return rows


def external_assignments():
    jobs, reused = {}, []
    digests = defaultdict(set)
    for setup in campaign.load_manifest()['scenarios'].values():
        digests[setup['dataset']].add(setup['data_sha256'])
    for row in external_rows():
        group, model, dataset, lookback, horizon, mode = (row[key] for key in
            ('group', 'model', 'dataset', 'lookback', 'horizon', 'mode'))
        task_id = external_id(group, model, dataset, lookback, horizon)
        prediction_indices = [0] if group == 'figure3' else FIGURE5_INDICES if group == 'figure5' else []
        if row['status'] == 'completed' and group not in EXTERNAL_PROFILES:
            log = campaign.WORK / row['raw_log']
            record, reason = external_audit.finished_log(log, 2025)
            if (not reason and record.get('data_sha256') in digests[dataset] and external_provenance(record, group)
                    and (not prediction_indices or set(prediction_indices).issubset(row['test_indices']))):
                reused.append(task_id)
                continue
        if group == 'figure5':
            table5_id = external_id('table5', model, dataset, lookback, horizon)
            if table5_id in jobs:
                jobs[table5_id]['prediction_indices'] = prediction_indices
                jobs[table5_id]['covers'].append(task_id)
                continue
        if group in EXTERNAL_PROFILES:
            options = []
        elif model == 'PatchTST' and group in ('table3', 'table5', 'figure5', 'figure3'):
            options = ['--patch-token-chunk', '512']
            if mode == 'MS':
                options.append('--patch-target-eval')
        else:
            options = ['--cuda-graph']
        jobs[task_id] = dict(task_id=task_id, group=group, dataset=dataset, model=model, lookback=lookback,
                             horizon=horizon, mode=mode, batch=row.get('expected_batch_size'),
                             prediction_indices=prediction_indices, covers=[], options=options)
    return list(jobs.values()), reused


def use_backup(scenario):
    return (scenario['dataset'] == 'pems07'
            or scenario['dataset'] == 'traffic' and scenario['mode'] == 'M' and scenario['horizon'] >= 336)


def training_weight(setup, size):
    config = setup['args']
    channels, epochs, batch = (config[name] for name in ('enc_in', 'train_epochs', 'batch_size'))
    windows = size / max(channels, 1)
    # Work estimate accounts for sample count, channel width, epoch budget and the frozen windows.
    return (windows / (500 * 1024))**0.55 * (1 + channels / 45)**0.5 * (epochs / 20) * (
        (setup['lookback'] + setup['horizon']) / 192)**0.6 * (32 / batch)**0.2


def external_weight(job, setups):
    if job['group'] in EXTERNAL_PROFILES:
        return 0.12
    setup = next((setup for setup in setups if setup['dataset'] == job['dataset']
                  and setup['mode'] == job['mode'] and setup['horizon'] == job['horizon']), None)
    if setup is None:
        raise ValueError(f'No corresponding frozen dataset and horizon for {job["task_id"]}')
    size = (campaign.WORKSPACE / setup['data_path']).stat().st_size
    model_factor = {'PatchTST': 4, 'TimeMixer': 2, 'TimeXer': 2}.get(job['model'], 1.5)
    return model_factor * training_weight(setup, size)


def build():
    manifest = campaign.load_manifest()
    setups = manifest['scenarios']
    by_scenario = defaultdict(list)
    for case in manifest['cases']:
        status = campaign.case_status(case)
        if status['state'] == 'ambiguous':
            raise ValueError(f'Ambiguous receipts for {case["case_id"]}')
        if status['state'] not in campaign.FINISHED:
            by_scenario[case['scenario_id']].append(case['case_id'])
    nodes = {name: dict(gpu=gpu, training=[], profiles=[], external=[]) for name, (gpu, _) in NODES.items()}
    nodes['backup']['profiles'] = manifest['hooks']['xlinear_profiles']
    load = dict.fromkeys(NODES, 0.0)
    load['backup'] = len(nodes['backup']['profiles']) * 0.12
    queue = []
    for scenario, case_ids in by_scenario.items():
        setup = setups[scenario]
        size = (campaign.WORKSPACE / setup['data_path']).stat().st_size
        weight = training_weight(setup, size) * len(case_ids)
        queue.append((use_backup(setup), weight, scenario, 'training', case_ids))
    external, reused = external_assignments()
    for job in external:
        pinned = (job['group'] in EXTERNAL_PROFILES or use_backup(job)
                  or job['model'] == 'PatchTST' and job['group'] in ('table5', 'figure3', 'figure5')
                  or job['group'] == 'table2' and job['dataset'] == 'traffic')
        queue.append((pinned, external_weight(job, setups.values()), job['task_id'], 'external', [job]))
    # Schedule known memory-heavy cases first, then balance estimated time after GPU throughput.
    for pinned, weight, _, kind, items in sorted(queue, reverse=True):
        owner = 'backup' if pinned else min(NODES, key=lambda name: ((load[name] + weight) / NODES[name][1], name))
        nodes[owner][kind].extend(items)
        load[owner] += weight
    for node in nodes.values():
        node['external'].sort(key=lambda job: (job['group'] not in EXTERNAL_PROFILES, job['group'], job['task_id']))
    return dict(schema=1, campaign_sha256=campaign.sha256(campaign.MANIFEST),
                model_sha256=campaign.current_model_digest(), frozen_at=campaign.stamp(),
                training_total=sum(map(len, by_scenario.values())), external_reused=sorted(reused), nodes=nodes)


def read():
    plan = json.loads(SHARDS.read_text(encoding='utf-8'))
    if (plan['schema'] != 1 or plan['campaign_sha256'] != campaign.sha256(campaign.MANIFEST)
            or plan['model_sha256'] != campaign.current_model_digest()):
        raise ValueError('Shard identities do not match the frozen campaign and model sources')
    return plan


def check(plan, compare_pending=False):
    manifest = campaign.load_manifest()
    cases = {case['case_id']: case for case in manifest['cases']}
    owners, external, profiles = defaultdict(set), [], []
    assigned = []
    if set(plan['nodes']) != set(NODES):
        raise ValueError('Shard node names differ from the three-node assignment')
    for name, node in plan['nodes'].items():
        if node['gpu'] != NODES[name][0]:
            raise ValueError(f'Unexpected GPU class for {name}')
        for case_id in node['training']:
            case = cases[case_id]
            owners[case['scenario_id']].add(name)
            assigned.append(case_id)
            if use_backup(case) and name != 'backup':
                raise ValueError(f'Memory-heavy case must run on backup: {case_id}')
        for job in node['external']:
            external.extend([job['task_id'], *job['covers']])
            if (job['group'] in EXTERNAL_PROFILES or use_backup(job)) and name != 'backup':
                raise ValueError(f'Incorrect node for {job["task_id"]}')
        if name != 'backup' and node['profiles']:
            raise ValueError(f'XLinear profiles must share the external profile GPU: {name}')
        profiles.extend(node['profiles'])
    if len(assigned) != len(set(assigned)) or len(assigned) != plan['training_total']:
        raise ValueError('Training assignments are duplicated or missing')
    if any(len(nodes) != 1 for nodes in owners.values()):
        raise ValueError('A scenario has been split across physical GPUs')
    if profiles != manifest['hooks']['xlinear_profiles']:
        raise ValueError('GPU profile matrix differs from the campaign manifest')
    expected_external = [external_id(row['group'], row['model'], row['dataset'], row['lookback'], row['horizon'])
                         for row in external_rows()]
    if Counter([*external, *plan['external_reused']]) != Counter(expected_external):
        raise ValueError('External assignments omit or duplicate an experiment')
    pending = {case_id for case_id, case in cases.items() if campaign.case_status(case)['state'] not in campaign.FINISHED}
    if not pending.issubset(assigned) or compare_pending and set(assigned) != pending:
        raise ValueError('Frozen assignments differ from training cases with no valid receipt')
    return {name: {kind: len(node[kind]) for kind in ('training', 'profiles', 'external')}
            for name, node in plan['nodes'].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('freeze', 'check'))
    args = parser.parse_args()
    plan = build() if args.action == 'freeze' else read()
    summary = check(plan, compare_pending=args.action == 'freeze')
    if args.action == 'freeze':
        with SHARDS.open('x', encoding='utf-8') as source:
            json.dump(plan, source, ensure_ascii=False, indent=2)
            source.write('\n')
    print(json.dumps(dict(nodes=summary, training_total=plan['training_total'],
                          external_reused=len(plan['external_reused'])), indent=2))


if __name__ == '__main__':
    main()
