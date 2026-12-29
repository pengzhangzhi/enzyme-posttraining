"""Independent synthetic check of the expected-minimum gradient."""
from itertools import product

import numpy as np


def verify(rewards, n):
    logits = np.array([-1.0, 0.2, 0.7])
    rewards = np.asarray(rewards)
    support = range(len(rewards))
    groups = np.asarray(list(product(support, repeat=n)))
    minima = rewards[groups].min(axis=1)

    def probabilities(x):
        weights = np.exp(x - x.max())
        return weights / weights.sum()

    def objective(x):
        return probabilities(x)[groups].prod(axis=1) @ minima

    p = probabilities(logits)
    refs = np.asarray(list(product(support, repeat=n - 1)))
    ref_min = rewards[refs].min(axis=1)
    ref_mass = p[refs].prod(axis=1)
    marginal = np.array([ref_mass @ (np.minimum(r, ref_min) - ref_min)
                         for r in rewards])
    gradient = n * p * (marginal - p @ marginal)
    step = 1e-5
    numerical = np.array([(objective(logits + step * direction)
                           - objective(logits - step * direction)) / (2 * step)
                          for direction in np.eye(len(logits))])
    np.testing.assert_allclose(gradient, numerical, atol=1e-9, rtol=1e-7)
    assert np.all(np.diff(marginal[np.argsort(rewards)]) >= 0)
    levels = np.unique(rewards)
    survival_sum = levels[0] + sum((b-a) * p[rewards >= b].sum()**n
                                   for a, b in zip(levels, levels[1:]))
    np.testing.assert_allclose(survival_sum, objective(logits), atol=1e-12)
    return np.max(abs(gradient - numerical))


if __name__ == "__main__":
    for scores in ([0, .4, 1], [0, 1, 1], [.4, .4, .4]):
        for size in (2, 10):
            error = verify(scores, size)
            print(f"scores={scores}, N={size}, max gradient error={error:.3g}")
