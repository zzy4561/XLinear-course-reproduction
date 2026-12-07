"""Freeze and rewrite multivariate XLinear for inference with the same weights."""

import torch
from torch import nn
from torch.nn import functional as F


STRATEGIES = ('temporal_fold', 'fold_matmul', 'fold_split', 'fold_split_matmul')


class FoldedXLinear(nn.Module):
    """Construct after loading a trained XLinear checkpoint and calling eval()."""

    def __init__(self, reference, strategy='fold_split_matmul'):
        super().__init__()
        if reference.feature != 'M' or any(layer.training for layer in reference.modules()):
            raise ValueError('Expected multivariate XLinear with all layers in eval mode.')
        if strategy not in STRATEGIES:
            raise ValueError(f'Unknown inference strategy: {strategy}')
        self.width = reference.d_model
        self.channels = reference.channel
        self.norm = reference.norm
        self.split = strategy.startswith('fold_split')
        self.matmul = strategy.endswith('matmul')
        self.strategy = strategy
        backbone = reference.backbone
        projection = backbone.projection[0]
        temporal_first, _, _, temporal_last, _ = backbone.en_attention.weight
        cross_first, _, _, cross_last, _ = backbone.ex_attention.weight
        head = reference.head[-1]

        def save(name, value):
            self.register_buffer(name, value.detach().clone(memory_format=torch.contiguous_format))

        # Fuse in float64 and round once to the checkpoint dtype. No high-precision
        # work is introduced at inference time.
        with torch.no_grad():
            temp_x, temp_token = (w.double() for w in temporal_first.weight.split(self.width, dim=1))
            proj, proj_bias = projection.weight.double(), projection.bias.double()
            offset = F.linear(backbone.glob_token.double(), temp_token)
            offset = offset + F.linear(proj_bias, temp_x, temporal_first.bias.double())
            save('folded_temporal', (temp_x @ proj).to(projection.weight.dtype))
            save('temporal_offset', offset.to(projection.weight.dtype))
            cross_x, cross_token = cross_first.weight.split(self.channels, dim=1)
            cross_bias = cross_x.double().sum(dim=1)[:, None] * proj_bias + cross_first.bias.double()[:, None]
            save('cross_bias', cross_bias.to(projection.weight.dtype))

        save('projection', projection.weight)
        save('projection_bias', projection.bias)
        save('global_token', backbone.glob_token)
        save('cross_x', cross_x)
        save('cross_token', cross_token)
        save('cross_out', cross_last.weight[self.channels:])
        save('cross_out_bias', cross_last.bias[self.channels:])
        save('head_bias', head.bias)
        if self.split:
            save('temporal_own', temporal_last.weight[:self.width])
            save('temporal_own_bias', temporal_last.bias[:self.width])
            save('temporal_token', temporal_last.weight[self.width:])
            save('temporal_token_bias', temporal_last.bias[self.width:])
            save('head_own', head.weight[:, :self.width])
            save('head_token', head.weight[:, self.width:])
        else:
            save('temporal_out', temporal_last.weight)
            save('temporal_out_bias', temporal_last.bias)
            save('head', head.weight)
        self.eval()

    def variable_gate(self, x, token):
        if self.matmul:
            x_mix = F.linear(self.cross_x @ x, self.projection)
            hidden = (self.cross_token @ token).add_(x_mix).add_(self.cross_bias).relu_()
            weights = (self.cross_out @ hidden).add_(self.cross_out_bias[:, None])
            return token.mul_(weights.sigmoid_())

        x_mix = F.linear(x.transpose(1, 2), self.cross_x).transpose(1, 2)
        x_hidden = F.linear(x_mix, self.projection).transpose(1, 2)
        hidden = F.linear(token.transpose(1, 2), self.cross_token)
        hidden.add_(x_hidden).add_(self.cross_bias.T).relu_()
        weights = F.linear(hidden, self.cross_out, self.cross_out_bias).sigmoid_()
        return token.mul_(weights.transpose(1, 2))

    def prepare(self, series):
        if self.training:
            raise RuntimeError('FoldedXLinear is an inference-only snapshot.')
        mean, scale = None, None
        if self.norm:
            mean = series.mean(dim=1, keepdim=True).detach()
            series = series - mean
            scale = (series.var(dim=1, keepdim=True, unbiased=False) + 1e-5).sqrt()
            series.div_(scale)
        x = series.transpose(1, 2)
        hidden = F.linear(x, self.folded_temporal).add_(self.temporal_offset).relu_()
        return x, hidden, mean, scale

    def finish(self, prediction, mean, scale):
        prediction = prediction.transpose(1, 2)
        if self.norm:
            prediction.mul_(scale).add_(mean)
        return prediction

    def forward(self, series):
        x, hidden, mean, scale = self.prepare(series)

        if self.split:
            # Consume the own-history branch before allocating its token counterpart.
            own = F.linear(hidden, self.temporal_own, self.temporal_own_bias).sigmoid_()
            own.mul_(F.linear(x, self.projection, self.projection_bias))
            prediction = F.linear(own, self.head_own, self.head_bias)
            del own
            tokens = F.linear(hidden, self.temporal_token, self.temporal_token_bias).sigmoid_()
            tokens.mul_(self.global_token)
            prediction.add_(F.linear(self.variable_gate(x, tokens), self.head_token))
        else:
            scores = F.linear(hidden, self.temporal_out, self.temporal_out_bias).sigmoid_()
            own_weights, token_weights = scores.split(self.width, dim=-1)
            own = own_weights * F.linear(x, self.projection, self.projection_bias)
            tokens = self.variable_gate(x, token_weights * self.global_token)
            prediction = F.linear(torch.cat((own, tokens), dim=-1), self.head, self.head_bias)

        return self.finish(prediction, mean, scale)


class TiledFoldedXLinear(FoldedXLinear):
    """Reduce temporary memory by evaluating disjoint feature tiles."""

    def __init__(self, reference, tile_width=512):
        if tile_width <= 0:
            raise ValueError('tile_width must be positive.')
        super().__init__(reference, 'fold_split_matmul')
        self.tile_width = tile_width

    def forward(self, series):
        x, hidden, mean, scale = self.prepare(series)
        low_cross = self.cross_x @ x
        prediction = self.head_bias.expand(x.shape[0], self.channels, -1).clone()
        for start in range(0, self.width, self.tile_width):
            features = slice(start, start + self.tile_width)
            project_tile = self.projection[features]
            own = F.linear(hidden, self.temporal_own[features], self.temporal_own_bias[features]).sigmoid_()
            own.mul_(F.linear(x, project_tile, self.projection_bias[features]))
            prediction.add_(F.linear(own, self.head_own[:, features]))
            del own

            tokens = F.linear(hidden, self.temporal_token[features], self.temporal_token_bias[features]).sigmoid_()
            tokens.mul_(self.global_token[..., features])
            cross = (self.cross_token @ tokens).add_(F.linear(low_cross, project_tile))
            cross.add_(self.cross_bias[:, features]).relu_()
            weights = (self.cross_out @ cross).add_(self.cross_out_bias[:, None]).sigmoid_()
            tokens.mul_(weights)
            prediction.add_(F.linear(tokens, self.head_token[:, features]))
            del tokens, cross, weights

        return self.finish(prediction, mean, scale)
