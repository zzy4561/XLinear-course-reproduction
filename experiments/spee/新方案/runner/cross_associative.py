from types import MethodType

import torch
from torch.nn import functional as F


def forward_associative(backbone, x, window_stats=None, source_history=None):
    projection = backbone.projection[0]
    encoder, activation, dropout, decoder, sigmoid = backbone.cross.weight
    target = backbone.projection(x[:, -1:, :])
    token = backbone.global_token.repeat([x.shape[0], 1, 1])
    temporal = backbone.temproal(torch.cat([target, token], dim=-1))
    origin = temporal[:, :, :backbone.d_model]
    token = temporal[:, :, backbone.d_model:].transpose(1, 2)

    # Contract the covariates before projection and add their shared bias once.
    covariate_weights = encoder.weight[:, :-1]
    sources = x if source_history is None else source_history
    mixed = F.linear(sources[:, :-1, :].transpose(1, 2), covariate_weights).transpose(1, 2)
    projected = F.linear(mixed, projection.weight).transpose(1, 2)
    projection_bias = projection.bias[:, None] * covariate_weights.sum(dim=1)
    logits = projected + projection_bias + token * encoder.weight[:, -1] + encoder.bias
    if window_stats is not None:
        mixed_stats = F.linear(window_stats[:, :-1].transpose(1, 2), covariate_weights).transpose(1, 2)
        logits = logits + F.linear(mixed_stats, backbone.spee_weight).transpose(1, 2)
    hidden = dropout(activation(logits.contiguous()))
    logit = F.linear(hidden, decoder.weight[-1:], decoder.bias[-1:])
    global_target = token * sigmoid(logit)
    return torch.cat([origin, global_target.transpose(1, 2)], dim=-1)


def enable_associative_channel_gate(model):
    if model.feature != 'MS' or model.backbone.projection[1].p != 0:
        raise ValueError('The associative channel gate requires XLinear MS with zero embedding dropout.')
    backbone = model.backbone
    backbone.forward = MethodType(forward_associative, backbone)
