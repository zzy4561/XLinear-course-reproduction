"""Sample faithful XLinear training steps on a reserved NVIDIA or ROCm GPU."""

import argparse
import csv
from functools import partial
from itertools import cycle, islice
import json
import math
import os
from pathlib import Path
import random
import re
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace


DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(DIRECTORY.parent))
import campaign


def selected_workloads(suite, ids, methods):
    tasks = {row['id']: row for row in suite['workloads']}
    cases = {case['case_id']: case for case in campaign.load_manifest()['cases']}
    siblings = {(case['scenario_id'], case['protocol'], case['seed'], case['method']): case
                for case in cases.values()}
    selected = []
    for task_id in dict.fromkeys(ids):
        row = tasks.get(task_id)
        if row is None or row['kind'] != 'training':
            raise ValueError(f'{task_id} is not an XLinear training workload in the suite')
        case = cases[row['case_id']]
        for method in dict.fromkeys(methods):
            key = (case['scenario_id'], case['protocol'], case['seed'], method)
            if key not in siblings:
                raise ValueError(f'{task_id} has no frozen {method} training case')
            selected.append((row, siblings[key]))
    return selected


def normal_uuid(value):
    return str(value or '').lower().removeprefix('gpu-').replace('-', '')


def nvidia_processes(uuid):
    args = ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits']
    result = subprocess.run(args, check=True, text=True, capture_output=True, timeout=10)
    processes = []
    selected = normal_uuid(uuid)
    for gpu, pid in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if not re.fullmatch(r'[0-9a-f]{32}', selected) or normal_uuid(gpu) == selected:
            processes.append(int(pid))
    return processes


def amd_processes(uuid):
    import amdsmi

    amdsmi.amdsmi_init()
    try:
        handles = amdsmi.amdsmi_get_processor_handles()
        if not handles:
            raise ValueError('AMD SMI detected no GPUs')
        matched = [handle for handle in handles
                   if uuid and normal_uuid(amdsmi.amdsmi_get_gpu_device_uuid(handle)) == normal_uuid(uuid)]
        return [int(process['pid']) for handle in matched or handles
                for process in amdsmi.amdsmi_get_gpu_process_list(handle)]
    finally:
        amdsmi.amdsmi_shut_down()


def idle_check(backend, uuid, allow_active=False):
    try:
        processes = amd_processes(uuid) if backend == 'rocm' else nvidia_processes(uuid)
        others = sorted(set(processes) - {os.getpid()})
    except Exception as error:
        if not allow_active:
            raise RuntimeError(f'Cannot verify GPU is idle using {backend} process telemetry: {error}') from error
        return dict(checked=False, override=True)
    if others and not allow_active:
        raise RuntimeError(f'Benchmark refused while other GPU processes are active (PIDs {others})')
    return dict(checked=True, competing_pids=others, override=allow_active)


def require_training(torch, device):
    """Reject devices that cannot run eager FP32 forward, backward and Adam."""
    try:
        model = torch.nn.Linear(8, 8).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        previous = model.weight.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        loss = model(torch.ones(8, 8, device=device)).square().mean()
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize(device)
        if not torch.isfinite(loss).item() or not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise RuntimeError('Nonfinite values after forward, backward or Adam')
        if torch.equal(model.weight.detach(), previous):
            raise RuntimeError('Adam did not change the training weights')
    except (RuntimeError, NotImplementedError) as error:
        raise RuntimeError(f'{device} cannot execute the eager FP32 training capability check: {error}') from error


def construct_model(config, case, setup, device, run_spee):
    method = case['method']
    from models import XLinear, XLinear_ES, XLinear_GT

    backbones = {'XLinear': XLinear.Model, 'XLinear-ES': XLinear_ES.Model, 'XLinear-GT': XLinear_GT.Model}
    model_config = SimpleNamespace(**vars(config), spee_mode=method)
    backbone = backbones[case['model']](model_config).float()
    split, channel, microbatch = campaign.execution_options(case)
    if case['activation'] != 'sigmoid':
        from gates import configure_gates
        configure_gates(backbone, activation=case['activation'])
    if split:
        from split_multivariate_gates import enable_split_multivariate_gates
        enable_split_multivariate_gates(backbone)
    channel_type = None
    if channel and setup['args']['embed_dropout'] == 0:
        from cross_associative import enable_associative_channel_gate
        enable_associative_channel_gate(backbone)
        channel_type = 'associative'
    elif channel:
        from cross_target import enable_last_channel_gate
        enable_last_channel_gate(backbone)
        channel_type = 'last-channel'
    forecast = run_spee.Forecast(backbone, config).to(device)
    return forecast, model_config, dict(microbatch_size=microbatch, split_multivariate_gates=split,
                                       ms_efficient_channel_gate=channel_type)


def timed(torch, device, operation, stream_time=False):
    is_gpu = device.type == 'cuda'
    if is_gpu:
        torch.cuda.synchronize(device)
    events = None
    if is_gpu and stream_time:
        events = [torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)]
        events[0].record()
    started = perf_counter()
    result = operation()
    if events:
        events[1].record()
    if is_gpu:
        torch.cuda.synchronize(device)
    elapsed = perf_counter() - started
    gpu_elapsed = events[0].elapsed_time(events[1]) / 1000 if events else None
    return elapsed, gpu_elapsed, result


def sampled_evaluation(torch, device, batches, steps, repeats, evaluate):
    steps = min(steps, len(batches))
    evaluate(batches[:1])
    measurements = []
    sample = cycle(batches)
    for _ in range(repeats):
        selected = tuple(islice(sample, steps))
        elapsed, _, _ = timed(torch, device, lambda: evaluate(selected))
        measurements.append(elapsed / steps)
    return median(measurements), steps


def save_sample(torch, model, model_config, case, output_dir):
    with TemporaryDirectory(prefix='checkpoint-benchmark-', dir=output_dir) as temporary:
        path = Path(temporary) / 'sample.pt'
        packet = dict(model_state_dict={name: value.detach().to('cpu', copy=True)
                                        for name, value in model.model.state_dict().items()},
                      config=vars(model_config), seed=case['seed'], method=case['method'],
                      activation=case['activation'])
        with path.open('wb') as output:
            torch.save(packet, output)
            output.flush()
            os.fsync(output.fileno())
        return path.stat().st_size


def save_resume_sample(run_spee, model, optimizer, scheduler, device, loaders, output_dir):
    with TemporaryDirectory(prefix='resume-benchmark-', dir=output_dir) as temporary:
        path = Path(temporary) / 'sample.resume.pt'
        ordered_loaders = [loaders[key] for key in ('train', 'val', 'test')]
        best_model = {name: value.detach().to('cpu', copy=True) for name, value in model.state_dict().items()}
        run_spee.save_state(path, 'benchmark', [dict(event='start'), dict(event='epoch', epoch=1)],
                            epoch=1, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), rng=run_spee.capture_rng(device, ordered_loaders),
                            best_model=best_model)
        return path.stat().st_size


def benchmark(torch, run_spee, case, setup, options, device, output_dir, data_dict, metric):
    started = perf_counter()
    seed = case['seed']
    torch.manual_seed(seed)
    random.seed(seed)
    run_spee.np.random.seed(seed)
    config = SimpleNamespace(**setup['args'])
    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    source = campaign.WORKSPACE / setup['data_path']
    data_seconds, _, loaded = timed(torch, device, lambda: run_spee.load_case(source, config, device, data_dict))
    splits, digest = loaded
    if digest != setup['data_sha256']:
        raise ValueError('Dataset fingerprint differs from the frozen experiment')
    recipe = (campaign.WORKSPACE / setup['recipe']) if setup['recipe'] else (campaign.REPO / setup['author_script'])
    if campaign.sha256(recipe) != setup['recipe_sha256']:
        raise ValueError('Recipe fingerprint differs from the frozen experiment')
    model, model_config, execution = construct_model(config, case, setup, device, run_spee)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loaders = {key: run_spee.loader(split, config, key != 'test', seed, case['protocol'])
               for key, split in splits.items()}
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.learning_rate, steps_per_epoch=len(loaders['train']),
        pct_start=float(getattr(config, 'pct_start', .3)), epochs=config.train_epochs)
    index_measurements = {key: timed(torch, device, lambda: run_spee.all_batches(loader, device))
                          for key, loader in loaders.items()}
    indices = {key: sample[2] for key, sample in index_measurements.items()}
    microbatch = execution['microbatch_size']
    step = (partial(run_spee.accumulated_train_step, microbatch_size=microbatch)
            if microbatch else run_spee.train_step)
    steps = min(options.steps, len(indices['train']))
    stream = cycle(indices['train'])
    model.train()

    def train(count):
        for batch in islice(stream, count):
            loss = step(model, optimizer, splits['train'], batch)
        return loss

    train(options.warmup)
    train_samples, gpu_samples = [], []
    for _ in range(options.repeats):
        elapsed, gpu, loss = timed(torch, device, lambda: train(steps), stream_time=True)
        if not math.isfinite(loss.item()):
            raise RuntimeError('Nonfinite sampled training loss')
        train_samples.append(elapsed / steps)
        if gpu is not None:
            gpu_samples.append(gpu / steps)
    train_peak = torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None
    val = partial(run_spee.validate, model, splits['val'], microbatch_size=microbatch)
    if case['mode'] == 'MS':
        def test(batches):
            batches = (part for batch in batches for part in batch.split(microbatch)) if microbatch else batches
            return run_spee.evaluate(model, splits['test'], batches, metric)
    else:
        test = partial(run_spee.multivariate_test, model, splits['test'], microbatch_size=microbatch)
    val_seconds, val_steps = sampled_evaluation(torch, device, indices['val'], options.eval_steps, options.repeats, val)
    test_seconds, test_steps = sampled_evaluation(torch, device, indices['test'], options.eval_steps, options.repeats, test)
    checkpoint = [timed(torch, device, lambda: save_sample(torch, model, model_config, case, output_dir))
                  for _ in range(options.repeats)]
    resume = [timed(torch, device, lambda: save_resume_sample(run_spee, model, optimizer, scheduler, device,
                                                              loaders, output_dir))
              for _ in range(options.repeats)]
    train_seconds = median(train_samples)
    return dict(
        status='complete', fit=True, wall_seconds=perf_counter() - started,
        gpu_seconds=sum(gpu_samples) * steps if gpu_samples else None,
        train_gpu_seconds_per_step=median(gpu_samples) if gpu_samples else None,
        dataset=case['dataset'], mode=case['mode'], lookback=case['lookback'], horizon=case['horizon'],
        activation=case['activation'], protocol=case['protocol'], seed=seed, precision='fp32-eager',
        cuda_graph=False, reference_cuda_graph=microbatch is None, protocol_match=microbatch is not None,
        data_sha256=digest, recipe_sha256=setup['recipe_sha256'], model_sha256=campaign.current_model_digest(),
        batch_size=config.batch_size, max_epochs=config.train_epochs, patience=config.patience,
        train_steps=steps, repeats=options.repeats, warmup_steps=options.warmup,
        work_units=steps * options.repeats, train_windows=len(splits['train'][0]),
        val_windows=len(splits['val'][0]), test_windows=len(splits['test'][0]),
        train_batches=len(indices['train']), val_batches=len(indices['val']), test_batches=len(indices['test']),
        train_seconds_per_step=train_seconds, train_step_samples_seconds=train_samples,
        optimizer_steps_per_second=1 / train_seconds, windows_per_second=config.batch_size / train_seconds,
        val_seconds_per_step=val_seconds, test_seconds_per_step=test_seconds,
        val_sample_batches=val_steps, test_sample_batches=test_steps,
        index_seconds={key: sample[0] for key, sample in index_measurements.items()},
        data_load_seconds=data_seconds, checkpoint_seconds=median(row[0] for row in checkpoint),
        checkpoint_bytes=checkpoint[0][2], resume_checkpoint_seconds=median(row[0] for row in resume),
        resume_checkpoint_bytes=resume[0][2],
        peak_train_allocated_gib=train_peak / 2**30 if train_peak is not None else None,
        peak_allocated_gib=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == 'cuda' else None,
        peak_reserved_gib=torch.cuda.max_memory_reserved(device) / 2**30 if device.type == 'cuda' else None,
        **execution)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True, help='Explicit visible GPU index, e.g. cuda:0 (also on ROCm)')
    parser.add_argument('--workload', nargs='+', required=True, help='One or more training IDs from suite.json')
    parser.add_argument('--methods', nargs='+', choices=('original', 'spee'), default=('original', 'spee'))
    parser.add_argument('--warmup', type=int, default=4)
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--eval-steps', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--allow-active', action='store_true', help='Override the GPU idle and process-telemetry checks')
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    if not re.fullmatch(r'cuda:\d+', options.device):
        parser.error('Use a CUDA or ROCm training device with an explicit index, e.g. cuda:0')
    if min(options.warmup, options.steps, options.eval_steps, options.repeats) < 1:
        parser.error('Warmup, steps, evaluation steps and repeats must be positive')
    target = options.output.resolve()
    if target.suffix != '.json' or not target.is_relative_to(campaign.PROJECT):
        parser.error('--output must be a .json file under 新方案')
    if target.exists():
        parser.error('--output already exists')
    try:
        suite = json.loads((DIRECTORY / 'suite.json').read_text(encoding='utf-8'))
        if suite['schema'] != 1:
            raise ValueError('Unsupported migration suite schema')
        workloads = selected_workloads(suite, options.workload, options.methods)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))

    import torch
    import run_spee
    sys.path.insert(0, str(campaign.REPO))
    from data_provider.data_factory import data_dict
    from utils.metrics import metric

    device = torch.device(options.device)
    if not torch.cuda.is_available() or device.index >= torch.cuda.device_count():
        parser.error(f'PyTorch does not expose {device} as a CUDA or ROCm training GPU')
    backend = 'rocm' if torch.version.hip else 'cuda'
    properties = torch.cuda.get_device_properties(device)
    uuid = getattr(properties, 'uuid', None)
    info = dict(device=str(device), backend=backend, hardware=properties.name, gpu_name=properties.name,
                gpu_uuid=str(uuid) if uuid else None, total_memory_gib=properties.total_memory / 2**30,
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda, rocm_version=torch.version.hip)
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report = dict(schema=1, suite_id=suite['suite_id'], precision='fp32-eager', created=campaign.stamp(),
                  **info, workloads=[])
    try:
        with campaign.gpu_lock():
            report['idle_check'] = idle_check(backend, uuid, options.allow_active)
            torch.cuda.set_device(device)
            require_training(torch, device)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('x', encoding='utf-8') as output:
                json.dump(report, output, ensure_ascii=False, allow_nan=False, indent=2)
            for row, case in workloads:
                idle_check(backend, uuid, options.allow_active)
                identity = dict(id=row['id'], case_id=case['case_id'], method=case['method'],
                                kind='training', **info)
                try:
                    values = benchmark(torch, run_spee, case, campaign.case_setup(case), options,
                                       device, target.parent, data_dict, metric)
                except torch.OutOfMemoryError as error:
                    values = dict(status='out-of-memory', fit=False, error=str(error))
                except (RuntimeError, ValueError, OSError, NotImplementedError) as error:
                    values = dict(status='failed', fit=False, error=str(error))
                report['workloads'].append(dict(identity, **values))
                with TemporaryDirectory(prefix='benchmark-report-', dir=target.parent) as temporary:
                    staging = Path(temporary) / target.name
                    staging.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                                       encoding='utf-8')
                    staging.replace(target)
                print(f'{row["id"]} {case["method"]}: {values["status"]}', flush=True)
    except (RuntimeError, OSError) as error:
        raise SystemExit(str(error)) from error
    return int(any(not row['fit'] for row in report['workloads']))


if __name__ == '__main__':
    raise SystemExit(main())
