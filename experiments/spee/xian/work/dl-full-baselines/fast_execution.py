"""Compact author windows and CUDA replay for comparator training."""

from itertools import islice

import numpy as np
import torch

from fast_repro import all_batches, index_loader


class CompactWindows:
    """Retain linear-size, overlapping views over the normalized author rows."""

    def __init__(self, dataset, config, device):
        self.size = len(dataset)
        target_start = config.seq_len - config.label_len
        target_length = config.label_len + config.pred_len
        values = self._rows(dataset.data_x, device)
        targets = values if dataset.data_y is dataset.data_x else self._rows(dataset.data_y, device)
        self.views = (self._windows(values, 0, config.seq_len),
                      self._windows(targets, target_start, target_length))
        if config.data != "PEMS":
            marks = self._rows(dataset.data_stamp, device)
            self.views += (self._windows(marks, 0, config.seq_len),
                           self._windows(marks, target_start, target_length))
        self._verify_author_windows(dataset)

    @staticmethod
    def _rows(values, device):
        return torch.as_tensor(np.ascontiguousarray(values, dtype=np.float32), device=device)

    def _windows(self, rows, offset, length):
        return rows[offset:].unfold(0, length, 1).transpose(1, 2)[:self.size]

    def _verify_author_windows(self, dataset):
        if any(len(view) != self.size for view in self.views):
            raise ValueError("Compact window count differs from the author loader")
        for index in (0, self.size // 2, self.size - 1):
            sample = dataset[index]
            for view, expected in zip(self.views, sample[:len(self.views)], strict=True):
                torch.testing.assert_close(view[index], torch.as_tensor(
                    expected, dtype=torch.float32, device=view.device), atol=0, rtol=0)

    def loader(self, config, shuffle):
        return index_loader(self.views, config, shuffle)

    def gather(self, index):
        return tuple(view[index] for view in self.views)

    def batches(self, loader, limit, device):
        return (self.gather(index) for index in all_batches(islice(loader, limit), device))


class ReplayedTraining:
    """Replay a graph of one complete optimizer update on the current indices."""

    def __init__(self, model, optimizer, config, device, windows, training_step):
        self.model = model
        self.optimizer = optimizer
        self.config = config
        self.device = device
        self.windows = windows
        self.training_step = training_step
        self.graph = None
        self.static_indices = None
        self.static_loss = None
        self.updates = 0
        self.learning_rate = optimizer.param_groups[0]["lr"]

    def _step(self, indices):
        return self.training_step(
            self.model, self.optimizer, self.windows.gather(indices), self.config, self.device,
        )

    def _update(self, indices):
        if self.updates < 3:
            self.updates += 1
            return self._step(indices)
        if self.graph is None:
            self.static_indices = indices.clone()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.static_loss = self._step(self.static_indices)
        self.static_indices.copy_(indices)
        self.graph.replay()
        self.updates += 1
        return self.static_loss

    def epoch(self, loader, limit):
        batches = all_batches(islice(loader, limit), self.device)
        losses = torch.empty(len(batches), device=self.device)
        for step, indices in enumerate(batches):
            losses[step].copy_(self._update(indices))
        return losses

    def apply_epoch_learning_rate(self):
        self.learning_rate.fill_(self.optimizer.param_groups[0]["lr"])
        self.optimizer.param_groups[0]["lr"] = self.learning_rate

    def close(self, steps):
        updates = {int(state["step"].item()) for state in self.optimizer.state.values()}
        if updates != {steps} or self.updates != steps:
            raise RuntimeError(f"Optimizer update counts {updates} differ from {steps} author batches")
        self.static_loss = None
        self.static_indices = None
        self.graph = None
