import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def unit_energy(values):
    centered = values - values.mean(axis=0)
    return centered / np.maximum(np.linalg.norm(centered, axis=0), 1e-6)


def neighbor_graph(scores, selection):
    weights = np.take_along_axis(scores, selection, axis=1)
    weights /= np.maximum(np.abs(weights).sum(axis=1, keepdims=True), 1e-6)
    c, k = selection.shape
    sources = selection.ravel()
    targets = np.repeat(np.arange(c), k)
    return csr_matrix((weights.ravel(), (targets, sources)), shape=(c, c))


def design(own, neighbors, starts):
    inputs = [np.ones_like(starts, dtype=np.float64)]
    inputs.extend(own[starts - lag] for lag in (1, 2, 3, 6, 12, 24, 48, 72, 96))
    if neighbors is not None:
        inputs.extend(neighbors[starts - lag] for lag in (1, 3, 6, 24))
    return np.column_stack(inputs)


def evaluate(serie, neighbor_values, n_train, begin_test):
    offsets = np.arange(96)
    train_starts = np.arange(96, n_train - 95, 3)
    test_starts = np.arange(begin_test, len(serie) - 95)
    train_indices = train_starts[:, None] + offsets
    test_indices = test_starts[:, None] + offsets
    squared = np.zeros(96)
    absolute = np.zeros(96)
    for sensor in range(serie.shape[1]):
        own = serie[:, sensor]
        other = None if neighbor_values is None else neighbor_values[:, sensor]
        x_train = design(own, other, train_starts)
        y_train = own[train_indices]
        gram = x_train.T @ x_train
        regularizer = 5 * np.eye(gram.shape[0])
        regularizer[0, 0] = 0
        coefficients = np.linalg.solve(gram + regularizer, x_train.T @ y_train)
        errors = design(own, other, test_starts) @ coefficients - own[test_indices]
        squared += np.square(errors).sum(axis=0)
        absolute += np.abs(errors).sum(axis=0)
    count = len(test_starts) * serie.shape[1]
    ranges = {'overall': slice(None), 'h1_6': slice(0, 6), 'h7_24': slice(6, 24), 'h25_96': slice(24, 96)}
    return {name: dict(mse=float(squared[span].mean() / count), mae=float(absolute[span].mean() / count))
            for name, span in ranges.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    frame = pd.read_csv(args.data)
    t = pd.to_datetime(frame.date).dt
    hours = t.day_of_week.to_numpy() * 24 + t.hour.to_numpy()
    raw = frame.drop(columns='date').to_numpy(dtype=np.float32, copy=True)
    n_train = int(0.7 * len(raw))
    begin_test = len(raw) - int(0.2 * len(raw))
    raw /= np.maximum(raw[:n_train].std(axis=0), 1e-8)
    seasonality = pd.DataFrame(raw[:n_train]).groupby(hours[:n_train]).mean().reindex(range(168)).to_numpy()
    residual = raw - seasonality[hours]
    training = residual[:n_train]
    phi = (training[1:] * training[:-1]).sum(0) / np.maximum(np.square(training[:-1]).sum(0), 1e-8)
    innovation = residual[1:] - phi.clip(-1, 1) * residual[:-1]
    scores = unit_energy(innovation[1:n_train - 1]).T @ unit_energy(innovation[:n_train - 2])
    np.fill_diagonal(scores, 0)
    routes = np.abs(scores)
    np.fill_diagonal(routes, -np.inf)
    selected = np.argpartition(routes, -8, axis=1)[:, -8:]
    rng = np.random.default_rng(2025)
    random_neighbors = np.array([rng.choice(np.delete(np.arange(scores.shape[0]), i), size=8, replace=False)
                                 for i in range(scores.shape[0])])
    results = {'method': 'seasonal residual, ridge per sensor, penalty=5, stride 3 on training, all test windows',
               'neighbor_selection': 'lag-one innovation cross-correlation, 8 inputs per output, scores from train only',
               'forecast_steps': 96, 'results': {}}
    features = {'own': None}
    for name, selection in (('random', random_neighbors), ('directed', selected)):
        operator = neighbor_graph(scores, selection)
        # Applying the fixed graph to each observed hour can be done in a streaming buffer.
        features[name] = (operator @ residual.T).T
    for name, values in features.items():
        results['results'][name] = evaluate(residual, values, n_train, begin_test)
        print(name, json.dumps(results['results'][name]), flush=True)
    args.output.write_text(json.dumps(results, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
