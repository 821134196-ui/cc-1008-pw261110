"""Deterministic linear-regression model with MSE loss (pure Python).

Per-sample loss: 0.5 * (dot(w, x) + b - y)^2, so per-sample gradients are
err * x (for w) and err (for b) with err = prediction - y. Workers report
*sums* of per-sample gradients, never means, so no sample-weight information
is lost in transit.
"""

import random


def make_dataset(n, dim, seed=0):
    """A synthetic y = <true_w, x> + true_b + tiny_noise dataset."""
    rng = random.Random(seed)
    true_w = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
    true_b = rng.uniform(-0.5, 0.5)
    data = []
    for _ in range(n):
        x = [rng.uniform(-1.0, 1.0) for _ in range(dim)]
        y = sum(wi * xi for wi, xi in zip(true_w, x)) + true_b + rng.uniform(-0.01, 0.01)
        data.append((x, y))
    return data


class LinearModel:
    def __init__(self, dim, seed=0):
        rng = random.Random(seed + 1000)
        self.w = [rng.uniform(-0.1, 0.1) for _ in range(dim)]
        self.b = 0.0

    def params(self):
        """Snapshot (copy) of current parameters, as broadcast to workers."""
        return (list(self.w), self.b)

    def set_params(self, w, b):
        self.w = list(w)
        self.b = float(b)


def grad_sum(samples, w, b):
    """Sum of per-sample gradients over `samples`.

    Returns (grad_w_list, grad_b, count). Summation order is the iteration
    order of `samples`; keeping one canonical order is what makes the
    single-process replay bitwise identical to the distributed run.
    """
    dim = len(w)
    gw = [0.0] * dim
    gb = 0.0
    for x, y in samples:
        err = sum(wi * xi for wi, xi in zip(w, x)) + b - y
        for j in range(dim):
            gw[j] += err * x[j]
        gb += err
    return gw, gb, len(samples)
