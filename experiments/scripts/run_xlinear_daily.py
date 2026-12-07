from pathlib import Path
import sys
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'XLinear-course-reproduction' / 'project'))
import controlled


run_controlled = controlled.run
evaluate_controlled = controlled.evaluate


def run_with_daily_errors(method, dataset, seed, device, logger, graph_mode=False):
    test_fields = {}

    @torch.no_grad()
    def evaluate(model, split, batch_size, shuffle=None):
        if shuffle is not None:
            return evaluate_controlled(model, split, batch_size, shuffle)

        model.eval()
        features, labels = split
        count = len(features) // batch_size * batch_size
        assert labels.shape[1:] == (96, 1)
        batches = torch.arange(count, device=features.device).split(batch_size)
        squared, absolute, daily_squared, daily_absolute = [], [], [], []
        for batch in batches:
            errors = model(features[batch]) - labels[batch]
            squared_errors = errors.square()
            absolute_errors = errors.abs()
            squared.append(squared_errors.mean())
            absolute.append(absolute_errors.mean())
            daily_squared.append(squared_errors.reshape(batch_size, 4, 24).mean(dim=(0, 2)))
            daily_absolute.append(absolute_errors.reshape(batch_size, 4, 24).mean(dim=(0, 2)))

        test_fields['test_windows'] = count
        test_fields['test_mse_by_day'] = torch.stack(daily_squared).mean(dim=0).cpu().tolist()
        test_fields['test_mae_by_day'] = torch.stack(daily_absolute).mean(dim=0).cpu().tolist()
        return torch.stack(squared).mean().item(), torch.stack(absolute).mean().item()

    def log(**fields):
        if 'test_mse' in fields:
            assert test_fields
            logger(**fields, **test_fields)
        else:
            logger(**fields)

    with patch.object(controlled, 'evaluate', evaluate):
        run_controlled(method, dataset, seed, device, log, graph_mode)


if __name__ == '__main__':
    with patch.object(controlled, 'run', run_with_daily_errors):
        controlled.main()
