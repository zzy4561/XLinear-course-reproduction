"""Check training values and gradients against the unoptimized SPEE model."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'repository'))

import torch
from models.XLinear import Model
from cross_associative import enable_associative_channel_gate
from cross_target import enable_last_channel_gate
from gates import configure_gates
from split_multivariate_gates import enable_split_multivariate_gates
from variate_tail import enable_variate_output_tail


class FastPathTests(unittest.TestCase):
    def compare_paths(self, mode, variant, optimize, embed_dropout, activation='sigmoid'):
        cfg = SimpleNamespace(seq_len=12, pred_len=5, d_model=8, enc_in=7,
                              t_ff=4, c_ff=4, usenorm=1, embed_dropout=embed_dropout,
                              head_dropout=0.1, t_dropout=0.1, c_dropout=0.15,
                              features=mode, spee_mode=variant)
        torch.manual_seed(2025)
        reference = configure_gates(Model(cfg), activation=activation)
        if variant == 'spee':
            with torch.no_grad():
                reference.backbone.spee_weight.normal_(std=0.1)
        accelerated = deepcopy(reference)
        optimize(accelerated)
        features = torch.randn(8, 12, 7)
        targets = torch.randn(8, 5, 7 if mode == 'M' else 1)
        rng = torch.get_rng_state()
        for model in (reference, accelerated):
            torch.set_rng_state(rng)
            prediction = model(features)
            (prediction - targets).square().mean().backward()
            if model is reference:
                expected = prediction.detach()
            else:
                torch.testing.assert_close(prediction, expected, atol=1e-6, rtol=1e-5)
        for (name, ref), (_, other) in zip(reference.named_parameters(), accelerated.named_parameters(), strict=True):
            torch.testing.assert_close(ref.grad, other.grad, atol=1e-6, rtol=1e-5, msg=name)

    def test_ms_associative(self):
        for variant in ('original', 'spee', 'no-exog-norm'):
            with self.subTest(variant=variant):
                self.compare_paths('MS', variant, enable_associative_channel_gate, embed_dropout=0)

    def test_ms_last_channel(self):
        self.compare_paths('MS', 'spee', enable_last_channel_gate, embed_dropout=0.2)

    def test_multivariate_split(self):
        for activation in ('sigmoid', 'swish', 'tanh'):
            with self.subTest(activation=activation):
                self.compare_paths('M', 'spee', enable_split_multivariate_gates,
                                   embed_dropout=0.2, activation=activation)

    def test_multivariate_tail(self):
        self.compare_paths('M', 'spee', enable_variate_output_tail, embed_dropout=0.2)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
