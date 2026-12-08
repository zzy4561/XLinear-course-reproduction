"""Checkpoint independent PatchTST series before the global BatchNorm."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class ChunkedPatchTST(nn.Module):
    """Use the upstream components with less transient memory per author batch."""

    def __init__(self, model, chunk_size, target_only, target_train_stats=False):
        super().__init__()
        if chunk_size < 1:
            raise ValueError("PatchTST chunk size must be positive")
        if model.encoder.conv_layers is not None or any(
            isinstance(module, nn.BatchNorm1d) for module in model.encoder.attn_layers.modules()
        ):
            raise ValueError("PatchTST chunking requires independent encoder layers before the terminal BatchNorm")
        if sum(isinstance(module, nn.BatchNorm1d) for module in model.encoder.norm.modules()) != 1:
            raise ValueError("PatchTST chunking requires the upstream terminal BatchNorm1d")
        if target_train_stats:
            norm = model.encoder.norm[1]
            if not (target_only and isinstance(norm, nn.BatchNorm1d) and norm.affine
                    and norm.track_running_stats and norm.momentum is not None):
                raise ValueError("Chunked target statistics require the upstream affine terminal BatchNorm")
        self.model = model
        self.chunk_size = chunk_size
        self.target_only = target_only
        self.target_train_stats = target_train_stats

    def _encode_series(self, series):
        encoded, _ = self.model.patch_embedding(series.unsqueeze(1))
        for layer in self.model.encoder.attn_layers:
            encoded, _ = layer(encoded)
        return encoded

    def _normalize_targets(self, chunks, channels):
        """Apply global BatchNorm to the final series while retaining all-series gradients."""
        norm = self.model.encoder.norm[1]
        counts = [len(chunk) for chunk in chunks]
        weights = chunks[0].new_tensor(counts).unsqueeze(1) / sum(counts)
        targets, statistics, offset = [], [], 0
        for chunk in chunks:
            first_target = (channels - 1 - offset) % channels
            if first_target < len(chunk):
                targets.append(chunk[first_target::channels])
            statistics.append(torch.var_mean(chunk, dim=(0, 1), correction=0))
            offset += len(chunk)

        variances, means = (torch.stack(values) for values in zip(*statistics, strict=True))
        mean = (means * weights).sum(0)
        variance = ((variances + (means - mean).square()) * weights).sum(0)
        samples = sum(counts) * chunks[0].shape[1]
        with torch.no_grad():
            norm.num_batches_tracked.add_(1)
            norm.running_mean.lerp_(mean, norm.momentum)
            norm.running_var.lerp_(variance * (samples / (samples - 1)), norm.momentum)

        selected = torch.cat(targets).unsqueeze(1)
        return (selected - mean) * torch.rsqrt(variance + norm.eps) * norm.weight + norm.bias

    def forward(self, x, x_mark, decoder, y_mark):
        # Match upstream per-series normalization and channel-major patch order.
        means = x.mean(1, keepdim=True).detach()
        centered = x - means
        stdev = torch.sqrt(torch.var(centered, dim=1, keepdim=True, unbiased=False) + 1e-5)
        centered = centered / stdev
        batch, length, channels = centered.shape
        series = centered.transpose(1, 2).reshape(batch * channels, length)

        chunks = []
        for part in series.split(self.chunk_size):
            if self.training and torch.is_grad_enabled():
                chunks.append(checkpoint(self._encode_series, part, use_reentrant=False, preserve_rng_state=True))
            else:
                chunks.append(self._encode_series(part))
        # The terminal BN sees all batch-series and patch positions once.
        if self.target_train_stats and self.training:
            normalized = self._normalize_targets(chunks, channels)
        else:
            encoded = chunks[0] if len(chunks) == 1 else torch.cat(chunks)
            del chunks
            normalized = self.model.encoder.norm(encoded)
            del encoded
            normalized = normalized.reshape(batch, channels, *normalized.shape[1:])
        if self.target_only:
            # All channels still affect training through the global BN moments.
            normalized = normalized[:, -1:]
            stdev, means = stdev[..., -1:], means[..., -1:]

        predicted = self.model.head(normalized.transpose(2, 3)).transpose(1, 2)
        return predicted * stdev + means
