"""Temporal weight sharing and the activation choices from XLinear Table 9."""

import math

from torch import nn
from torch.nn import functional as F


ACTIVATIONS = {
    "sigmoid": nn.Sigmoid,
    "swish": nn.SiLU,
    "tanh": nn.Tanh,
    "softmax": lambda: nn.Softmax(dim=-1),
}


class TiedTemporalGate(nn.Module):
    """Bind the decoder matrix to the scaled transpose of the encoder matrix."""

    def __init__(self, original):
        super().__init__()
        self.encoder = original.weight[0]
        self.dropout = original.weight[2]
        self.decoder_bias = original.weight[3].bias
        self.activation = original.weight[4]
        self.scale = math.sqrt(self.encoder.in_features / self.encoder.out_features)

    def forward(self, x):
        hidden = self.dropout(self.encoder(x).relu())
        logits = F.linear(hidden, self.encoder.weight.T * self.scale, self.decoder_bias)
        return x * self.activation(logits)


def configure_gates(model, *, tied=False, activation="sigmoid"):
    backbone = model.backbone
    temporal_name = "temproal" if hasattr(backbone, "temproal") else "en_attention"
    for name in (temporal_name, "cross", "ex_attention"):
        gate = getattr(backbone, name, None)
        if gate is not None:
            gate.weight[4] = ACTIVATIONS[activation]()
    if tied:
        setattr(backbone, temporal_name, TiedTemporalGate(getattr(backbone, temporal_name)))
    return model
