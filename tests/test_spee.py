from types import SimpleNamespace
import unittest

import torch

from models import XLinear, XLinear_ES, XLinear_GT


def config(features, **overrides):
    return SimpleNamespace(**{
        'features': features, 'seq_len': 4, 'pred_len': 2, 'd_model': 3,
        'enc_in': 3, 'c_ff': 2, 't_ff': 2, 'usenorm': 1,
        'embed_dropout': .3, 'head_dropout': .2, 't_dropout': .1, 'c_dropout': .1,
        **overrides,
    })


def deterministic_context_forecast(model):
    backbone = model.backbone
    gate = backbone.cross if hasattr(backbone, 'cross') else backbone.ex_attention
    with torch.no_grad():
        backbone.projection[0].weight.zero_()
        backbone.projection[0].bias.zero_()
        encoder = gate.weight[0]
        encoder.weight.zero_()
        encoder.weight[0, 0] = 1
        encoder.bias.fill_(1)
        decoder = gate.weight[3]
        decoder.weight.zero_()
        decoder.weight[-1, 0] = 1
        decoder.bias.zero_()
        head = model.head[1]
        head.weight.zero_()
        head.weight[:, -model.d_model] = 1
        head.bias.zero_()


def gate_input(model, history, seed=None):
    backbone = model.backbone
    gate = backbone.cross if hasattr(backbone, 'cross') else backbone.ex_attention
    inputs = []
    hook = gate.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach().clone()))
    try:
        if seed is not None:
            torch.manual_seed(seed)
        with torch.no_grad():
            model(history)
    finally:
        hook.remove()
    return inputs[0]


class SpeeTest(unittest.TestCase):
    def setUp(self):
        self.history = torch.tensor([[[-1., 0., 3.], [0., 2., 4.], [0., 3., 2.], [2., 2., 1.]]])

    def test_zero_initialization_preserves_original_weights_forward_and_rng(self):
        for model_type in (XLinear.Model, XLinear_GT.Model):
            for mode in ('M', 'MS'):
                with self.subTest(model=model_type.__module__, mode=mode):
                    torch.manual_seed(2025)
                    baseline = model_type(config(mode))
                    baseline_rng = torch.get_rng_state()
                    expected = baseline(self.history)
                    expected_rng = torch.get_rng_state()

                    torch.manual_seed(2025)
                    changed = model_type(config(mode, spee_mode='spee'))
                    self.assertTrue(torch.equal(torch.get_rng_state(), baseline_rng))
                    for name, value in baseline.state_dict().items():
                        torch.testing.assert_close(changed.state_dict()[name], value, rtol=0, atol=0)
                    self.assertEqual(set(changed.state_dict()) - set(baseline.state_dict()), {'backbone.spee_weight'})
                    self.assertEqual(changed.backbone.spee_weight.numel(), 2 * baseline.d_model)
                    torch.testing.assert_close(changed(self.history), expected, rtol=0, atol=0)
                    self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))

    def test_external_translation_changes_forecast_only_with_mean(self):
        shifted = self.history.clone()
        shifted[..., 0] += 1
        for model_type in (XLinear.Model, XLinear_GT.Model):
            for mode in ('original', 'spee', 'spee-mean', 'spee-logstd'):
                with self.subTest(model=model_type.__module__, mode=mode):
                    model = model_type(config('MS', spee_mode=mode)).eval()
                    deterministic_context_forecast(model)
                    if mode != 'original':
                        with torch.no_grad():
                            model.backbone.spee_weight[0].fill_(1)
                    before = model(self.history)[..., -1]
                    after = model(shifted)[..., -1]
                    if mode in ('spee', 'spee-mean'):
                        self.assertTrue(torch.all(after > before))
                    else:
                        torch.testing.assert_close(after, before, rtol=0, atol=0)

    def test_post_dropout_statistics_enter_only_vgm_and_exclude_ms_target(self):
        for model_type in (XLinear.Model, XLinear_GT.Model):
            for mode in ('M', 'MS'):
                with self.subTest(model=model_type.__module__, mode=mode):
                    model = model_type(config(mode, spee_mode='spee-mean', embed_dropout=1.0))
                    original = gate_input(model, self.history, seed=11)
                    with torch.no_grad():
                        model.backbone.spee_weight[:, 0].fill_(1)
                    changed = gate_input(model, self.history, seed=11)

                    source_count = 2 if mode == 'MS' and model_type == XLinear.Model else 3
                    expected_stats = self.history.mean(1)[:, :source_count].clone()
                    if mode == 'MS' and model_type == XLinear_GT.Model:
                        expected_stats[:, -1] = 0
                    expected_diff = expected_stats.unsqueeze(1).expand(-1, model.d_model, -1)
                    torch.testing.assert_close(changed[..., :source_count], expected_diff, rtol=0, atol=0)
                    torch.testing.assert_close(changed[..., source_count:], original[..., source_count:], rtol=0, atol=0)

    def test_constant_statistics_are_frozen_and_masked_for_gt_ms(self):
        stats = torch.tensor([[1., 10.], [2., 20.], [3., 30.]])
        model = XLinear_GT.Model(config('MS', spee_mode='spee-constant', spee_constant_stats=stats)).eval()
        self.assertIn('spee_constant_stats', dict(model.named_buffers()))
        stats.zero_()
        before = gate_input(model, self.history)
        with torch.no_grad():
            model.backbone.spee_weight[:, 0].fill_(1)
        after = gate_input(model, self.history)
        offset = torch.tensor([1., 2., 0.]).expand_as(after[..., :3])
        torch.testing.assert_close(after[..., :3] - before[..., :3], offset)
        torch.testing.assert_close(after[..., 3:], before[..., 3:], rtol=0, atol=0)

    def test_gradients_only_reach_selected_statistic(self):
        for method, active in (('spee-mean', 0), ('spee-logstd', 1)):
            with self.subTest(method=method):
                model = XLinear.Model(config('MS', spee_mode=method)).eval()
                deterministic_context_forecast(model)
                model(self.history).sum().backward()
                gradients = model.backbone.spee_weight.grad
                self.assertGreater(gradients[:, active].abs().sum().item(), 0)
                self.assertEqual(gradients[:, 1 - active].abs().sum().item(), 0)

    def test_no_exog_norm_retains_original_temporal_branch_and_gt_target(self):
        for model_type in (XLinear.Model, XLinear_GT.Model):
            for mode in ('M', 'MS'):
                with self.subTest(model=model_type.__module__, mode=mode):
                    torch.manual_seed(2025)
                    baseline = model_type(config(mode))
                    torch.manual_seed(2025)
                    changed = model_type(config(mode, spee_mode='no-exog-norm'))
                    self.assertEqual(set(baseline.state_dict()), set(changed.state_dict()))
                    before = gate_input(baseline, self.history.repeat(8, 1, 1), seed=118)
                    after = gate_input(changed, self.history.repeat(8, 1, 1), seed=118)
                    src_count = 2 if mode == 'MS' and model_type == XLinear.Model else 3
                    self.assertGreater((after[..., :2] - before[..., :2]).abs().sum().item(), 0)
                    torch.testing.assert_close(after[..., src_count:], before[..., src_count:], rtol=0, atol=0)
                    if mode == 'MS' and model_type == XLinear_GT.Model:
                        torch.testing.assert_close(after[..., 2], before[..., 2], rtol=0, atol=0)

    def test_constant_windows_and_no_external_channel(self):
        model = XLinear.Model(config('MS', spee_mode='spee-logstd', enc_in=1)).eval()
        self.assertTrue(torch.isfinite(model(torch.ones(2, 4, 1))).all())
        model = XLinear.Model(config('MS', spee_mode='spee-logstd')).eval()
        self.assertTrue(torch.isfinite(model(torch.ones(2, 4, 3))).all())

    def test_es_ablation_receives_no_spee_parameters(self):
        torch.manual_seed(2025)
        original = XLinear_ES.Model(config('MS')).eval()
        torch.manual_seed(2025)
        unchanged = XLinear_ES.Model(config('MS', spee_mode='spee')).eval()
        self.assertEqual(set(original.state_dict()), set(unchanged.state_dict()))
        torch.testing.assert_close(unchanged(self.history), original(self.history), rtol=0, atol=0)
