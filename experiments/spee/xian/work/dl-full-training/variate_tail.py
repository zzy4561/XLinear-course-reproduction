"""Compute the observed VGM outputs for full multivariate XLinear."""

from functools import partial
from weakref import proxy

import torch
from torch import nn
from torch.nn import functional as F


def variate_tail(gate, inputs):
    encoder, relu, dropout, decoder, activation = gate.weight
    offset = decoder.out_features // 2
    hidden = dropout(relu(encoder(inputs)))
    logits = F.linear(hidden, decoder.weight[offset:], decoder.bias[offset:])
    return inputs[..., offset:] * activation(logits)


def forecast_tail(backbone, inputs):
    embedded = backbone.projection(inputs)
    context = backbone.glob_token.repeat([len(inputs), 1, 1])
    temporal = backbone.en_attention(torch.cat((embedded, context), dim=-1))
    origin, tokens = temporal.split(backbone.d_model, dim=-1)
    variates = torch.cat((embedded, tokens), dim=1).permute(0, 2, 1)
    context = backbone.ex_attention(variates).permute(0, 2, 1)
    return torch.cat((origin, context), dim=-1)


def enable_variate_output_tail(model):
    backbone = model.backbone
    gate = backbone.ex_attention
    if not isinstance(gate.weight[-1], (nn.Sigmoid, nn.SiLU, nn.Tanh)):
        raise ValueError('VGM output-tail computation requires Sigmoid, Swish, or Tanh.')
    gate.forward = partial(variate_tail, proxy(gate))
    backbone.forward = partial(forecast_tail, proxy(backbone))
