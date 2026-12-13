"""Small Elman network with full backpropagation through each input window."""

import numpy as np


def forward(weights, inputs):
    wx, wh, bh, wy, by = weights
    states = [np.zeros((len(inputs), len(bh)))]
    for xt in inputs.transpose(1, 0, 2):
        states.append(np.tanh(xt @ wx + states[-1] @ wh + bh))
    return states[-1] @ wy + by, states


def loss_and_grad(weights, inputs, target):
    predicted, h = forward(weights, inputs)
    error = predicted - target
    dy = 2 * error / error.size
    dwx, dwh, dbh, dwy, dby = grads = [np.zeros_like(w) for w in weights]
    dwy[:] = h[-1].T @ dy
    dby[:] = dy.sum(axis=0)
    dh = dy @ weights[3].T
    for t in reversed(range(inputs.shape[1])):
        dz = dh * (1 - h[t + 1] ** 2)
        dwx += inputs[:, t].T @ dz
        dwh += h[t].T @ dz
        dbh += dz.sum(axis=0)
        dh = dz @ weights[1].T
    return np.mean(error**2), grads


def train(inputs, target, seed=7, hidden=12, epochs=12):
    """Fit one shared, three-output predictor with minibatch Adam."""
    rng = np.random.default_rng(seed)
    weights = [
        rng.normal(0, 0.3, (3, hidden)),
        rng.normal(0, 0.15, (hidden, hidden)),
        np.zeros(hidden),
        rng.normal(0, 0.2, (hidden, 3)),
        np.zeros(3),
    ]
    m = [np.zeros_like(w) for w in weights]
    v = [np.zeros_like(w) for w in weights]
    step = 0
    for _ in range(epochs):
        idx = rng.permutation(len(inputs))
        for offset in range(0, len(idx), 128):
            batch = idx[offset : offset + 128]
            _, grads = loss_and_grad(weights, inputs[batch], target[batch])
            step += 1
            for j, grad in enumerate(grads):
                m[j] = 0.9 * m[j] + 0.1 * grad
                v[j] = 0.999 * v[j] + 0.001 * grad**2
                weights[j] -= (
                    0.003
                    * (m[j] / (1 - 0.9**step))
                    / (np.sqrt(v[j] / (1 - 0.999**step)) + 1e-8)
                )
    return weights
