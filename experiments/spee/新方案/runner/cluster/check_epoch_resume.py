"""Compare uninterrupted and resumed XLinear training across an epoch boundary."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch


RUNNER = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(RUNNER), str(RUNNER.parent / 'repository')]
import run_spee
from epoch_checkpoint import read_state, save_state
from models.XLinear import Model
from utils.metrics import metric
from utils.tools import adjust_learning_rate


class SimulatedInterruption(Exception):
    pass


def compare(directory, device, graph, protocol):
    config = SimpleNamespace(seq_len=8, pred_len=4, d_model=8, enc_in=3, t_ff=16, c_ff=8,
                             usenorm=1, embed_dropout=.15, head_dropout=.2, t_dropout=.2, c_dropout=.1,
                             features='M', batch_size=4, train_epochs=3, learning_rate=.002,
                             patience=5, lradj='type3')
    args = SimpleNamespace(device=device, activation='sigmoid', variate_output_tail=False,
                           split_multivariate_gates=False, checkpoint_activations=False,
                           protocol=protocol, max_epochs=None, cuda_graph=graph, microbatch_size=None,
                           save_predictions=4, prediction_indices=None, save_checkpoint=True)
    generator = torch.Generator().manual_seed(739)
    splits = {}
    for name, count in (('train', 28), ('val', 8), ('test', 8)):
        inputs = torch.randn(count, 8, 3, generator=generator).to(device)
        targets = inputs[:, -4:] * .3
        splits[name] = (inputs, targets)

    def train(tag, recovery=None):
        rows = recovery[2] if recovery else []
        log = directory / f'{tag}.jsonl'
        run_spee.run_case('spee', config, splits, 2025, args, Model, metric,
                          adjust_learning_rate, lambda **fields: rows.append(fields), log,
                          recovery=recovery)
        packet = torch.load(log.with_suffix('.checkpoint.pt'), map_location='cpu', weights_only=True)
        return rows, packet['model_state_dict']

    reference, weights = train(f'{protocol}-{graph}-reference')
    path = directory / f'{protocol}-{graph}.resume.pt'

    def interrupt_after_first(*args, **fields):
        save_state(*args, **fields)
        if fields['epoch'] == 1:
            raise SimulatedInterruption()

    with patch.object(run_spee, 'save_state', interrupt_after_first):
        try:
            train(f'{protocol}-{graph}-resumed', (path, 'fixture', [], None))
        except SimulatedInterruption:
            pass
        else:
            raise AssertionError('Fixture did not interrupt')
    state = read_state(path, 'fixture')
    recovered, reloaded = train(f'{protocol}-{graph}-resumed',
                               (path, 'fixture', list(state['history']), state))
    assert recovered[-1]['resume_count'] == 1
    assert recovered[-1]['updates'] == reference[-1]['updates'] == 21
    for before, after in zip(reference[1:-1], recovered[1:-1], strict=True):
        for metric_name in ('train_mse', 'val_mse', 'learning_rate'):
            torch.testing.assert_close(before[metric_name], after[metric_name], rtol=1e-6, atol=1e-7)
    for name in weights:
        torch.testing.assert_close(weights[name], reloaded[name], rtol=1e-6, atol=1e-7, msg=name)
    for metric_name in ('test_mse', 'test_mae'):
        torch.testing.assert_close(reference[-1][metric_name], recovered[-1][metric_name], rtol=1e-6, atol=1e-7)
    print(f'Passed {device} {protocol} graph={graph} epoch resume')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = RUNNER.parent / 'results/cluster/resume-verification'
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        compare(Path(temporary), args.device, False, 'controlled')
        compare(Path(temporary), args.device, args.device == 'cuda', 'official')


if __name__ == '__main__':
    main()
