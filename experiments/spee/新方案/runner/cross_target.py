from types import MethodType

from torch.nn import functional as F


def forward_last_channel(gate, x):
    encoder, activation, dropout, decoder, sigmoid = gate.weight
    hidden = dropout(activation(encoder(x)))
    # Parameter views keep the complete decoder and give unused rows zero gradients.
    logit = F.linear(hidden, decoder.weight[-1:], decoder.bias[-1:])
    return x[..., -1:] * sigmoid(logit)


def enable_last_channel_gate(model):
    if model.feature != 'MS':
        raise ValueError('The last-channel gate is only valid for XLinear MS forecasts.')
    gate = model.backbone.cross
    gate.forward = MethodType(forward_last_channel, gate)
