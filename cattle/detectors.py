"""Fit on normal history, then score only windows ending at the current sample."""

import numpy as np
from scipy.spatial.distance import cdist

from . import rnn
from .data import DAY

HISTORY = 6
WINDOW = 4
MODELS = ("Mahalanobis", "RNN", "Matrix profile")


def windows(x, width):
    """Overlapping (sample, time, channel) views for a single animal."""
    return np.lib.stride_tricks.sliding_window_view(x, width, axis=0).swapaxes(1, 2)


def profile(query, reference):
    """Exact, non-z-normalized Euclidean AB join on multichannel windows."""
    q = query.reshape(len(query), -1)
    ref = reference.reshape(len(reference), -1)
    return np.concatenate(
        [cdist(q[k : k + 256], ref).min(axis=1) for k in range(0, len(q), 256)]
    )


def standardize(model, i, x, start):
    slots = np.arange(start, start + len(x)) % DAY
    return (x - model["baseline"][i, slots]) / model["scale"][i]


def fit(x):
    """Estimate per-cow daily cycles and train the three detectors."""
    if x.ndim != 3 or x.shape[1] % DAY or x.shape[2] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected complete days of finite, three-channel data")
    daily = x.reshape(len(x), -1, DAY, 3)
    baseline = daily.mean(axis=1)
    residuals = (daily - baseline[:, None]).reshape(x.shape)
    scale = residuals.std(axis=1)
    if np.any(scale < 1e-8):
        raise ValueError("Insufficient variation for scaling")
    z = residuals / scale[:, None]
    precision = np.linalg.inv(np.cov(z.reshape(-1, 3).T) + 1e-5 * np.eye(3))
    pairs = np.concatenate([windows(cow, HISTORY + 1) for cow in z])
    weights = rnn.train(pairs[:, :-1], pairs[:, -1])
    return dict(
        baseline=baseline,
        scale=scale,
        precision=precision,
        reference=np.stack([windows(cow, WINDOW) for cow in z]),
        **{f"w{i}": w for i, w in enumerate(weights)},
    )


def score(model, i, history, current):
    """Each row is scored independently of later rows, even in batch mode."""
    context = windows(np.vstack([history[-HISTORY:], current]), HISTORY + 1)
    mahal = np.sqrt(((current @ model["precision"]) * current).sum(axis=1))
    predicted, _ = rnn.forward([model[f"w{k}"] for k in range(5)], context[:, :-1])
    error = np.linalg.norm(predicted - current, axis=1)
    distance = profile(context[:, -WINDOW:], model["reference"][i])
    return np.column_stack([mahal, error, distance])


def score_interval(model, x, start, end):
    result = []
    for i, cow in enumerate(x):
        z = standardize(model, i, cow[start - HISTORY : end], start - HISTORY)
        result.append(score(model, i, z[:HISTORY], z[HISTORY:]))
    return np.stack(result)
