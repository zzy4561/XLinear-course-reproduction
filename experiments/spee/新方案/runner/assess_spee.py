"""Assess the frozen SPEE pilot from validated receipts without running models."""

import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean, median, stdev

from campaign import (
    ABLATIONS, FINISHED, PILOT, PROJECT, SEEDS, WORKSPACE, case_status, load_manifest,
    log_artifact, open_attempts, pair_discrepancies, rel, stamp, valid_number,
)


REPORTS = PROJECT / 'reports' / 'spee'
INFERENCE = PROJECT / 'results' / 'profiles' / 'do425012-inference.json'
SYNTHETIC = PROJECT / 'results' / 'mechanism' / 'summary.json'
METRICS = ('mse', 'mae')
DATASETS = {'425012': 'DO425012', 'etth1': 'ETTh1', 'etth2': 'ETTh2'}
THRESHOLDS = {'mean_relative_mse_pct_max': -1., 'mean_relative_mae_pct_max': 1.,
              'seeds_with_lower_mse_min': 2, 'required_seed_pairs': len(SEEDS)}


def summarize(values):
    return {'mean': mean(values), 'sample_sd': stdev(values) if len(values) > 1 else None}


def at_most(value, limit):
    return value <= limit or math.isclose(value, limit, rel_tol=0, abs_tol=1e-12)


def report_run(row):
    if row['state'] in FINISHED:
        result = row['result']
        return {'state': row['state'], 'log': row['log'], 'updates': result['updates'],
                **{metric: result[f'test_{metric}'] for metric in METRICS}}
    return {'state': row['state'], 'reason': row.get('reason')}


def assess_pairs(rows, method):
    pairs, receipts = [], []
    for seed in SEEDS:
        original = rows[seed, 'original']
        variant = rows[seed, method]
        receipt = {'seed': seed, 'original': report_run(original), 'variant': report_run(variant)}
        receipts.append(receipt)
        if original['state'] not in FINISHED or variant['state'] not in FINISHED:
            continue
        issues = pair_discrepancies((original, variant))
        if issues:
            receipt['mismatched_fields'] = issues[0]['fields']
            continue
        before = receipt['original']
        after = receipt['variant']
        if any(before[metric] <= 0 or after[metric] < 0 for metric in METRICS):
            receipt['mismatched_fields'] = ['invalid_metric_for_relative_change']
            continue
        pairs.append({'seed': seed, 'original': before, 'variant': after, 'relative_change_pct': {
            metric: 100 * (after[metric] / before[metric] - 1) for metric in METRICS
        }})

    summary = {field: {metric: summarize([pair[field][metric] for pair in pairs]) for metric in METRICS}
               for field in ('original', 'variant', 'relative_change_pct')} if pairs else None
    return {'method': method, 'matched_pairs': len(pairs), 'expected_pairs': len(SEEDS),
            'pairs': pairs, 'receipts': receipts, 'summary': summary,
            'seeds_with_lower_mse': sum(pair['relative_change_pct']['mse'] < 0 for pair in pairs)}


def primary_assessment(rows):
    primary = assess_pairs(rows, 'spee')
    checks = None
    if primary['matched_pairs'] == len(SEEDS):
        changes = primary['summary']['relative_change_pct']
        checks = {'mean_relative_mse': at_most(changes['mse']['mean'], THRESHOLDS['mean_relative_mse_pct_max']),
                  'mean_relative_mae': at_most(changes['mae']['mean'], THRESHOLDS['mean_relative_mae_pct_max']),
                  'improved_seeds': primary['seeds_with_lower_mse'] >= THRESHOLDS['seeds_with_lower_mse_min']}
    status = 'pending' if checks is None else ('passed' if all(checks.values()) else 'failed')
    return dict(primary, dataset='425012', mode='MS', lookback=96, horizon=96,
                thresholds=THRESHOLDS, state=status, checks=checks)


def inference_assessment(path, rows, pairs):
    if not path.is_file():
        return {'state': 'pending', 'reason': '尚无独立推理计时收据'}
    try:
        profile = json.loads(path.read_text(encoding='utf-8'))
        if tuple(profile[key] for key in ('dataset', 'features', 'input_length', 'horizon')) != ('425012', 'MS', 96, 96):
            raise ValueError('数据集或预测任务与主验收不同')
        for pair in pairs:
            seed = pair['seed']
            original, spee = (rows[seed, method] for method in ('original', 'spee'))
            checkpoints = [log_artifact(row['result'], 'checkpoint_file', WORKSPACE / row['log'], False)
                           for row in (original, spee)]
            recorded = [Path(profile[key]).resolve() for key in ('original_checkpoint', 'spee_checkpoint')]
            if [path.resolve() for path in checkpoints] == recorded:
                break
        else:
            raise ValueError('计时权重与同种子有效配对不一致')
        for field in ('batch_size', 'data_sha256', 'hardware', 'torch_version'):
            if profile[field] != original['start'][field]:
                raise ValueError(f'计时与有效配对的 {field} 不一致')
        if not profile['execution'].startswith('FP32 eager CUDA events'):
            raise ValueError('收据不是约定的独立推理测量')
        for method in ('original', 'spee'):
            samples = profile['per_call_ms'][method]
            if len(samples) != 512 or any(not valid_number(value) or value <= 0 for value in samples):
                raise ValueError('计时样本不足或无效')
            if not math.isclose(profile['median_ms'][method], median(samples), rel_tol=1e-8):
                raise ValueError('中位时延与原始计时样本不符')
        slowdown = 100 * (profile['median_ms']['spee'] / profile['median_ms']['original'] - 1)
        if not math.isclose(slowdown, profile['spee_overhead_pct'], abs_tol=1e-8):
            raise ValueError('时延增量与原始计时样本不符')
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as error:
        return {'state': 'invalid', 'receipt': str(path), 'reason': str(error)}
    return {'state': 'passed' if at_most(slowdown, 5) else 'failed', 'receipt': str(path), 'seed': seed,
            'median_ms': profile['median_ms'], 'relative_overhead_pct': slowdown, 'target_overhead_pct': 5.}


def synthetic_assessment():
    if not SYNTHETIC.is_file():
        return {'state': 'pending'}
    with SYNTHETIC.open(encoding='utf-8') as file:
        summary = json.load(file)
    return {'state': 'available', 'source': rel(SYNTHETIC), 'all_checks_pass': summary['all_checks_pass'],
            'seeds': summary['protocol']['seeds'], 'group_metrics': summary['group_metrics']}


def assess(inference_path):
    active = open_attempts()
    groups = {key: {} for key in PILOT}
    for case in load_manifest()['cases']:
        if case['phase'] != 'pilot':
            continue
        row = dict(case, **case_status(case))
        if row['case_id'] in active and row['state'] not in FINISHED:
            row['state'] = 'awaiting-finish'
        groups[case['dataset'], case['mode']][case['seed'], case['method']] = row

    main = groups[PILOT[0]]
    primary = primary_assessment(main)
    ablations = [assess_pairs(main, method) for method in ABLATIONS]
    secondary = [dict(assess_pairs(groups[dataset, mode], 'spee'), dataset=dataset, mode=mode)
                 for dataset, mode in PILOT[1:]]
    # Secondary prior results only enter this report after a valid campaign pair exists.
    secondary = [{key: value for key, value in row.items() if key != 'receipts'}
                 for row in secondary if row['matched_pairs']]
    return {'schema': 1, 'generated_at': stamp(), 'primary': primary, 'ablations': ablations,
            'secondary': secondary, 'inference': inference_assessment(inference_path, main, primary['pairs']),
            'synthetic': synthetic_assessment()}


def format_metric(stats, relative=False):
    center, spread = stats['mean'], stats['sample_sd']
    if relative:
        return f'{center:+.3f}%' if spread is None else f'{center:+.3f}% ± {spread:.3f} pp'
    return f'{center:.6g}' if spread is None else f'{center:.6g} ± {spread:.2g}'


def summary_row(name, metrics):
    summary = metrics['summary']
    items = [name, f"{metrics['matched_pairs']}/{metrics['expected_pairs']}"]
    for field in ('original', 'variant', 'relative_change_pct'):
        items.append(' / '.join(format_metric(summary[field][metric], field == 'relative_change_pct') for metric in METRICS))
    return '| ' + ' | '.join(items) + ' |'


def markdown(report):
    primary = report['primary']
    phrase = {'pending': '待定', 'passed': '达到预设误差门槛', 'failed': '未达到预设误差门槛'}[primary['state']]
    lines = ['# SPEE 首轮实验判定', '', f"收据快照 {report['generated_at']}", '',
             '## DO425012 主验收', '',
             f"**{phrase}。** MS 96→96 已核验 {primary['matched_pairs']}/{primary['expected_pairs']} 个种子配对。",
             '预设标准为三种子配对平均 MSE 变化 ≤ −1%，平均 MAE 变化 ≤ +1%，至少两个种子的 MSE 下降。',
             '变化按每个种子的 SPEE 相对原版计算，再对种子取平均。', '']
    if primary['state'] == 'pending':
        lines += ['下表为当前局部实测，三组配对齐备后作判定。', '']
    else:
        lines += [f"MSE 下降的种子数为 {primary['seeds_with_lower_mse']}/3。", '']
    lines += ['| 种子 | 原版 MSE / MAE | SPEE MSE / MAE | 配对变化 MSE / MAE |',
              '|---|---:|---:|---:|']
    changes = {pair['seed']: pair['relative_change_pct'] for pair in primary['pairs']}
    for receipt in primary['receipts']:
        seed = receipt['seed']
        columns = [' / '.join(f'{receipt[key][metric]:.6g}' for metric in METRICS)
                   if receipt[key]['state'] in FINISHED else '待收据' for key in ('original', 'variant')]
        delta = ' / '.join(f'{changes[seed][metric]:+.3f}%' for metric in METRICS) if seed in changes else '—'
        lines.append(f'| {seed} | {columns[0]} | {columns[1]} | {delta} |')

    rows = [('DO425012 SPEE', primary)]
    rows.extend((f"DO425012 {row['method']}", row) for row in report['ablations'])
    rows.extend((f"{DATASETS[row['dataset']]} {row['mode']} SPEE", row) for row in report['secondary'])
    available = [(name, row) for name, row in rows if row['matched_pairs']]
    if available:
        lines += ['', '## 已配对的汇总与消融', '',
                  '少于三种子的行是阶段性实测。数值显示均值 ± 样本标准差，单种子仅显示实测值。', '',
                  '| 配置 | 配对 | 原版 MSE / MAE | 方法 MSE / MAE | 配对变化 MSE / MAE |',
                  '|---|---:|---:|---:|---:|']
        lines.extend(summary_row(name, row) for name, row in available)

    latency = report['inference']
    lines += ['', '## 推理时延', '']
    if latency['state'] in {'passed', 'failed'}:
        original, spee = (latency['median_ms'][key] for key in ('original', 'spee'))
        verdict = '达到' if latency['state'] == 'passed' else '超出'
        lines.append(f"种子 {latency['seed']} 的原版和 SPEE 中位时延分别为 {original:.5g} ms 和 {spee:.5g} ms。"
                     f"相对变化 {latency['relative_overhead_pct']:+.2f}%，{verdict} +5% 的推理时延门槛。")
    else:
        lines.append(latency['reason'] + '，暂不判定。')

    synthetic = report['synthetic']
    if synthetic['state'] == 'available':
        lines += ['', '## 独立合成机制实验', '',
                  ('预设合成机制和安慰剂检查均通过。' if synthetic['all_checks_pass'] else '有预设合成检查未通过。'),
                  '下表是合成测试集三种子均值。真实数据主验收只使用上面的课程配对。', '',
                  '| 条件 | 方法 | 测试 MSE | 测试 MAE | 估计外生水平效应 |', '|---|---|---:|---:|---:|']
        for group in synthetic['group_metrics']:
            label = '存在设定效应' if group['regime'] == 'positive' else '安慰剂'
            lines.append(f"| {label} | {group['method']} | {group['test_mse']['mean']:.6g} | "
                         f"{group['test_mae']['mean']:.6g} | {group['estimated_level_slope']['mean']:.6g} |")
        lines += ['', '[合成实验收据](../../results/mechanism/summary.json)']
    return '\n'.join(lines) + '\n'


def write_report(path, content):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(content, encoding='utf-8')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inference-receipt', type=Path, default=INFERENCE)
    args = parser.parse_args()
    report = assess(args.inference_receipt)
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_report(REPORTS / 'pilot-assessment.json', json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    write_report(REPORTS / 'pilot-assessment.md', markdown(report))
    print(f"Pilot decision: {report['primary']['state']} ({report['primary']['matched_pairs']}/{len(SEEDS)} paired).")


if __name__ == '__main__':
    main()
