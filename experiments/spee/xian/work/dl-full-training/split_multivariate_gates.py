"""Evaluate native multivariate gates without concatenating their inputs."""

from functools import partial
from weakref import proxy

import torch
from torch import nn
from torch.nn import functional as F

from gates import TiedTemporalGate
from models.XLinear import Forcast_multi


ELEMENTWISE = (nn.Sigmoid, nn.SiLU, nn.Tanh)


def split_temporal(gate, embedded, global_token, *, tied):
    width = embedded.shape[-1]
    if tied:
        encoder, relu, dropout = gate.encoder, F.relu, gate.dropout
        weight, bias, activation = encoder.weight.T * gate.scale, gate.decoder_bias, gate.activation
    else:
        encoder, relu, dropout, decoder, activation = gate.weight
        weight, bias = decoder.weight, decoder.bias

    history_logits = F.linear(embedded, encoder.weight[:, :width], encoder.bias)
    token_logits = F.linear(global_token, encoder.weight[:, width:])
    hidden = dropout(relu(history_logits + token_logits))

    history_weight = activation(F.linear(hidden, weight[:width], bias[:width]))
    token_weight = activation(F.linear(hidden, weight[width:], bias[width:]))
    return embedded * history_weight, global_token * token_weight


def split_variate(gate, embedded, tokens):
    encoder, relu, dropout, decoder, activation = gate.weight
    batch, channels, _ = embedded.shape
    history_weight = encoder.weight[:, :channels].unsqueeze(0).expand(batch, -1, -1)
    token_weight = encoder.weight[:, channels:].unsqueeze(0).expand(batch, -1, -1)
    history_scores = torch.bmm(history_weight, embedded)
    scores = torch.baddbmm(history_scores, token_weight, tokens)
    # Match the native linear output layout so dropout sees the same shape and ordering.
    hidden = dropout(relu(scores.transpose(1, 2).contiguous() + encoder.bias))
    logits = F.linear(hidden, decoder.weight[channels:], decoder.bias[channels:])
    return tokens * activation(logits).transpose(1, 2)


def forecast_split(backbone, inputs):
    embedded = backbone.projection(inputs)
    origin, tokens = backbone.en_attention(embedded, backbone.glob_token)
    context = backbone.ex_attention(embedded, tokens)
    return torch.cat((origin, context), dim=-1)


def enable_split_multivariate_gates(model):
    backbone = model.backbone
    if getattr(model, 'feature', None) != 'M' or not isinstance(backbone, Forcast_multi):
        raise ValueError('Split gates require the full multivariate XLinear backbone.')
    temporal = backbone.en_attention
    variate = backbone.ex_attention
    tied = isinstance(temporal, TiedTemporalGate)
    temporal_activation = temporal.activation if tied else temporal.weight[-1]
    if not isinstance(temporal_activation, ELEMENTWISE) or not isinstance(variate.weight[-1], ELEMENTWISE):
        raise ValueError('Split gates require Sigmoid, Swish, or Tanh.')
    temporal.forward = partial(split_temporal, proxy(temporal), tied=tied)
    variate.forward = partial(split_variate, proxy(variate))
    backbone.forward = partial(forecast_split, proxy(backbone))
