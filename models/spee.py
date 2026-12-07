import torch
from torch import nn
from torch.nn import functional as F


def configure_spee(model, configs):
    mode = getattr(configs, 'spee_mode', 'original')
    if mode not in ('original', 'spee', 'spee-mean', 'spee-logstd', 'spee-constant', 'no-exog-norm'):
        raise ValueError(f'Unknown SPEE mode: {mode}')
    if mode != 'original' and not model.norm:
        raise ValueError('SPEE and its normalization ablation require instance normalization.')
    model.spee_mode = mode
    if mode in ('original', 'no-exog-norm'):
        return

    projection_weight = model.backbone.projection[0].weight
    model.backbone.spee_weight = nn.Parameter(projection_weight.new_zeros((model.d_model, 2)))
    if mode == 'spee-constant':
        stats = getattr(configs, 'spee_constant_stats', None)
        if not isinstance(stats, torch.Tensor) or stats.shape != (model.channel, 2):
            raise ValueError('SPEE constant statistics must have shape [channels, 2].')
        stats = stats.detach().to(projection_weight).clone()
        if not torch.isfinite(stats).all():
            raise ValueError('SPEE constant statistics must be finite.')
        model.register_buffer('spee_constant_stats', stats)


def forward_backbone(model, normalized, means, stdev, original_history):
    if model.spee_mode == 'original':
        return model.backbone(normalized)
    if model.spee_mode == 'no-exog-norm':
        source_history = original_history.transpose(1, 2)
        if model.feature != 'M':
            source_history = torch.cat((source_history[:, :-1], normalized[:, -1:]), dim=1)
        return model.backbone(normalized, None, source_history)

    if model.spee_mode == 'spee-constant':
        stats = model.spee_constant_stats.unsqueeze(0).expand(len(normalized), -1, -1)
    else:
        window_means = means.transpose(1, 2)
        window_logstd = stdev.transpose(1, 2).log()
        if model.spee_mode == 'spee-mean':
            window_logstd = torch.zeros_like(window_logstd)
        elif model.spee_mode == 'spee-logstd':
            window_means = torch.zeros_like(window_means)
        stats = torch.cat((window_means, window_logstd), dim=-1)

    # MS uses the last channel as target, including the GT all-channel backbone.
    if model.feature != 'M':
        stats = torch.cat((stats[:, :-1], torch.zeros_like(stats[:, -1:])), dim=1)
    return model.backbone(normalized, stats)


def project_multivariate(projection, history, source_history):
    if source_history is None:
        embedded = projection(history)
        return embedded, embedded

    embedded = projection[0](history)
    source = projection[0](source_history)
    # Use one author-shaped dropout mask for both views in the normalization ablation.
    mask = projection[1](torch.ones_like(embedded))
    return embedded * mask, source * mask


def augment_sources(backbone, embedded, window_stats):
    if window_stats is None or embedded.shape[1] == 0:
        return embedded
    return embedded + F.linear(window_stats, backbone.spee_weight)
