"""Inference readout using only an issued base forecast and observations through issue time."""

import torch
from torch import nn


class CommonModeReadout(nn.Module):
    """Restore an independently predicted shared component in standardized sensor units."""

    def __init__(self, basis, weekly_template, coefficients, blend):
        super().__init__()
        rank, n_features, horizon = coefficients.shape
        if basis.shape[1] != rank or weekly_template.shape != (168, rank) or len(blend) != horizon:
            raise ValueError('Incompatible sensor basis, weekly template, coefficients or blend.')
        self.history = n_features - 1
        self.horizon = horizon
        for name, v in [('basis', basis), ('weekly_template', weekly_template),
                        ('coefficients', coefficients), ('blend', blend)]:
            self.register_buffer(name, v.detach().contiguous().clone())
        self.register_buffer('past_offsets', torch.arange(1-self.history, 1, device=basis.device), persistent=False)
        self.register_buffer('future_offsets', torch.arange(1, horizon+1, device=basis.device), persistent=False)

    def aggregate_forecast(self, observed, issue_hours):
        # Hour zero is Thursday 00:00; the weekly template begins Monday 00:00.
        phase = (issue_hours + 72)[:, None]
        ref_past = self.weekly_template[(phase+self.past_offsets).remainder(168)]
        ref_future = self.weekly_template[(phase+self.future_offsets).remainder(168)]
        history = (observed @ self.basis - ref_past).permute(2, 0, 1)
        design = torch.cat((history, torch.ones_like(history[..., :1])), dim=-1)
        return (design @ self.coefficients).permute(1, 2, 0) + ref_future

    def forward(self, base_prediction, observed, issue_hours):
        aggregate = self.aggregate_forecast(observed, issue_hours)
        discrepancy = (aggregate - base_prediction @ self.basis) * self.blend[None, :, None]
        return base_prediction + discrepancy @ self.basis.T
