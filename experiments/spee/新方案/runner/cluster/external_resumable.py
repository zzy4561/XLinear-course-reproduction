"""Run archived comparator recipes with epoch checkpoints for eager training."""

import argparse
import hashlib
import importlib.util
from itertools import islice
import math
import os
from pathlib import Path
import subprocess
import sys
import time


RUNNER = Path(__file__).resolve().parents[1]
PROJECT = RUNNER.parent
WORK = PROJECT.parent / 'xian' / 'work'
SOURCE = WORK / 'dl-full-baselines' / 'run_baselines.py'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def training_identity(module, metadata, sources, args, device, checkpoints):
    recipe = module.HERE / metadata['architecture_recipe']
    if not recipe.is_file():
        recipe = module.RTSF / 'script.md' if metadata['model'] == 'RLinear' else module.TSLIB / 'run.py'
    options = {name: getattr(args, name) for name in ('cpu_threads', 'patch_token_chunk',
                                                       'patch_target_eval', 'patch_target_train_stats')}
    return checkpoints.run_identity(dict(metadata=metadata, options=options, sources=sources,
                                         author_recipe=sha256(module.AUTHOR / metadata['author_recipe']),
                                         architecture_recipe=sha256(recipe),
                                         hardware=module.torch.cuda.get_device_name(device)
                                         if device.type == 'cuda' else 'CPU'))


def resume_training(module, checkpoints, state_path, identity, model, optimizer, scheduler, loaders,
                    config, device, args, metrics, tools, record, compact=None):
    if compact is not None:
        raise ValueError('CUDA graph training requires a whole-case restart')
    train, val, testing = ordered_loaders = [loaders[key] for key in ('train', 'val', 'test')]
    history = [dict(event='start')]
    checkpoint, best_val, best_epoch, stale, steps = None, math.inf, None, 0, 0
    epoch = 0
    training_seconds = elapsed = 0.0
    cap = min(config.train_epochs, args.max_epochs or config.train_epochs)
    state = checkpoints.read_state(state_path, identity)
    if state is not None:
        epoch, history = state['epoch'], state['history']
        if not 0 < epoch <= cap:
            raise ValueError('Saved comparator epoch is outside its training budget')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        checkpoints.restore_rng(state['rng'], device, ordered_loaders)
        checkpoint, best_val, best_epoch = state['best_model'], state['best_val'], state['best_epoch']
        stale, steps = state['stale'], state['steps']
        training_seconds, elapsed = state['training_seconds'], state['elapsed']
        for row in history[1:]:
            record(**row)
        del state
        print(f'Resuming {state_path.stem} after epoch {epoch}/{cap}', flush=True)

    started = time.perf_counter()
    while epoch < cap and stale < config.patience:
        epoch += 1
        model.train()
        epoch_start = time.perf_counter()
        losses = []
        next_progress = epoch_start + 60
        total_batches = min(len(train), args.max_train_batches or len(train))
        for batch_index, batch in enumerate(islice(train, args.max_train_batches), start=1):
            losses.append(module.training_step(model, optimizer, batch, config, device, args.microbatch_size))
            if time.perf_counter() >= next_progress:
                module.synchronize(device)
                now = time.perf_counter()
                record(event='train_progress', epoch=epoch, epoch_batches_completed=batch_index,
                       epoch_batches_total=total_batches, epoch_train_seconds=now - epoch_start)
                next_progress = now + 60
        losses = module.torch.stack(losses)
        train_mse = losses.mean().item()
        training_seconds += time.perf_counter() - epoch_start
        steps += len(losses)
        val_mse = module.validation(model, islice(val, args.max_eval_batches), config, device, args.microbatch_size)
        # Keep the author's test-loader RNG draw after each validation.
        iter(testing)
        if not math.isfinite(train_mse) or not math.isfinite(val_mse):
            raise RuntimeError(f'Non-finite training/validation loss at epoch {epoch}')
        if val_mse <= best_val:
            best_val, best_epoch, stale = val_mse, epoch, 0
            checkpoint = {name: value.detach().to('cpu', copy=True) for name, value in model.state_dict().items()}
        else:
            stale += 1
        row = dict(event='epoch', epoch=epoch, train_mse=train_mse, val_mse=val_mse, updates=steps,
                   learning_rate=float(optimizer.param_groups[0]['lr']))
        history.append(row)
        record(**row)
        if stale < config.patience:
            tools.adjust_learning_rate(optimizer, scheduler, epoch, config, printout=False)
        checkpoints.save_state(state_path, identity, history, epoch=epoch, model=model.state_dict(),
                               optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                               rng=checkpoints.capture_rng(device, ordered_loaders), best_model=checkpoint,
                               best_val=best_val, best_epoch=best_epoch, stale=stale, steps=steps,
                               training_seconds=training_seconds, elapsed=elapsed + time.perf_counter() - started)

    model.load_state_dict(checkpoint)
    scores, examples, tested = module.test(model, islice(testing, args.max_eval_batches), config, device, metrics,
                                           args.prediction_indices, args.microbatch_size)
    if args.prediction_indices and sorted(examples['test_indices']) != sorted(set(args.prediction_indices)):
        raise ValueError(f'One or more requested example indices are outside {tested} test windows')
    return dict(**scores, test_windows=tested, epochs=epoch, best_epoch=best_epoch, best_val_mse=best_val,
                updates=steps, seconds=elapsed + time.perf_counter() - started,
                training_seconds=training_seconds), examples


def install_resume(module, checkpoints):
    sources = {path.name: sha256(path) for path in (Path(__file__), Path(checkpoints.__file__), SOURCE,
               module.HERE / 'patch_token_chunk.py', WORK / 'dl-full-training/run_full.py')}
    sources['author_commit'] = subprocess.check_output(
        ['git', '-C', str(module.AUTHOR), 'rev-parse', 'HEAD'], text=True).strip()
    native_run_case, native_finished, native_train = module.run_case, module.finished_trial, module.train_case

    def run_case(job, args, defaults, author_loader, metrics, tools, device):
        if args.group in module.PROFILE_MODELS:
            return native_run_case(job, args, defaults, author_loader, metrics, tools, device)
        state_path = None

        def finished(path, metadata):
            nonlocal state_path
            complete = native_finished(path, metadata)
            state_path = path.with_suffix('.resume.pt')
            if not complete:
                checkpoint_path = path.with_suffix('.checkpoint.pt')
                train_accuracy = native_train
                if not args.cuda_graph:
                    identity = training_identity(module, metadata, sources, args, device, checkpoints)

                    def train_accuracy(*arguments):
                        return resume_training(module, checkpoints, state_path, identity, *arguments)

                def train(model, *arguments):
                    scores, examples = train_accuracy(model, *arguments)
                    # The archived trainer returns with the validation-best model loaded.
                    weights = {name: value.detach().cpu() for name, value in model.state_dict().items()}
                    temporary = checkpoint_path.with_suffix('.pt.partial')
                    with temporary.open('wb') as stream:
                        module.torch.save(weights, stream)
                        stream.flush()
                        os.fsync(stream.fileno())
                    temporary.replace(checkpoint_path)
                    return dict(scores, checkpoint_file=checkpoint_path.name), examples

                module.train_case = train
            return complete

        module.finished_trial = finished
        try:
            result = native_run_case(job, args, defaults, author_loader, metrics, tools, device)
        finally:
            module.finished_trial = native_finished
            module.train_case = native_train
        if state_path is not None:
            state_path.unlink(missing_ok=True)
            state_path.with_suffix('.pt.partial').unlink(missing_ok=True)
        return result

    module.run_case = run_case


def main():
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--plan', action='store_true')
    args, _ = parser.parse_known_args()
    if not (args.plan or '-h' in sys.argv or '--help' in sys.argv):
        if args.output is None or not args.output.resolve().is_relative_to(PROJECT) or args.output.resolve() == PROJECT:
            parser.error('--output must be a subdirectory of 新方案')
        sys.argv.extend(['--output', str(args.output.resolve())])
    sys.path.insert(0, str(RUNNER))
    import epoch_checkpoint

    sys.path.insert(0, str(SOURCE.parent))
    spec = importlib.util.spec_from_file_location('archived_comparators', SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    install_resume(module, epoch_checkpoint)
    module.main()


if __name__ == '__main__':
    main()
