"""Exact *population* marginal rewards on the enumerated landscape.

During training, marginal rewards are estimated from `M` reference groups
drawn from the batch.  Because the single-mutation generator has a fully
enumerable categorical distribution (19L = 6,916 mutations), the quantity those
estimators approximate can also be computed in closed form.  Experiment 4 uses
that to ask how accurate the estimate has to be.

Both functions take the generator's full categorical distribution and return
the exact marginal reward of *every* support point, so the estimator can be
scored against ground truth rather than against a larger Monte Carlo run.
"""
from __future__ import annotations

import torch


def exact_best_of_n_marginal(
    probs: torch.Tensor,
    activity: torch.Tensor,
    N: int,
) -> torch.Tensor:
    """`E[max(0, r(x) - max of N-1 i.i.d. draws)]` for every support point.

    For a non-negative variable, `E[max(0, r - Z)] = integral_0^r P(Z < s) ds`,
    and `Z` is the maximum of `N - 1` i.i.d. draws, so `P(Z < s) = F(s^-)^(N-1)`
    with `F` the activity CDF.  `F` is a step function on the support, so the
    integral is a finite sum over the distinct values below `r`.

    `probs` and `activity` are flat and aligned; `activity` must be the same
    normalisation used in training.  Returns a tensor shaped like `activity`.
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    p = probs.double().flatten()
    a = activity.double().flatten()
    if N == 1:
        return a.reshape(activity.shape).to(activity.dtype)

    vals, inv = torch.unique(a, return_inverse=True)        # ascending
    mass = torch.zeros_like(vals).index_put_((inv,), p, accumulate=True)
    cdf = mass.cumsum(0).clamp(max=1.0)                     # F(v_k)

    # integral_0^{v_m} F(s^-)^{N-1} ds = sum_{k<m} F(v_k)^{N-1} (v_{k+1}-v_k)
    gaps = vals[1:] - vals[:-1]
    contrib = cdf[:-1].pow(N - 1) * gaps                    # for k = 1..K-1
    at_value = torch.cat([vals.new_zeros(1), contrib.cumsum(0)])
    return at_value[inv].reshape(activity.shape).to(activity.dtype)


def exact_hypervolume_marginal(
    probs: torch.Tensor,
    rewards: torch.Tensor,
    N: int,
    reference_point: tuple[float, float] = (0.0, 0.0),
    max_cells: int = 120_000_000,
) -> torch.Tensor | None:
    """Exact expected hypervolume contribution of every support point.

    The contribution of candidate `x` over a reference set `S` is the area
    dominated by `x` and by nothing in `S`.  A point `(a, b)` of that rectangle
    survives all `N - 1` references with probability `(1 - S_ab)^(N-1)`, where
    `S_ab = P(X >= a and Y >= b)`, so

        g(x) = sum_{a <= x1, b <= x2} dx_a dy_b (1 - S_ab)^(N-1)

    which is a 2-D prefix sum -- one pass gives the answer for all candidates
    at once.  Returns `None` if the grid would exceed `max_cells`.
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    p = probs.double().flatten()
    r = rewards.double().reshape(-1, 2)
    rx, ry = reference_point

    xs, xi = torch.unique(r[:, 0], return_inverse=True)
    ys, yi = torch.unique(r[:, 1], return_inverse=True)
    A, B = xs.numel(), ys.numel()
    if A * B > max_cells:
        return None

    # Survival grid uses only the mass above the reference point, matching
    # metrics.exact_expected_hypervolume.
    keep = (p > 0) & (r[:, 0] > rx) & (r[:, 1] > ry)
    P = torch.zeros((A, B), dtype=torch.float64, device=p.device)
    P.index_put_((xi[keep], yi[keep]), p[keep], accumulate=True)
    S = P.flip(0).cumsum(0).flip(0)
    S = S.flip(1).cumsum(1).flip(1)
    S = S.clamp(0.0, 1.0)

    dx = (xs - torch.cat([xs.new_tensor([rx]), xs[:-1]])).clamp(min=0)
    dy = (ys - torch.cat([ys.new_tensor([ry]), ys[:-1]])).clamp(min=0)

    W = dx[:, None] * dy[None, :] * (1.0 - S).pow(N - 1)
    prefix = W.cumsum(0).cumsum(1)                          # [A, B]
    out = prefix[xi, yi]
    # A candidate at or below the reference point contributes nothing.
    out = torch.where((r[:, 0] > rx) & (r[:, 1] > ry), out, out.new_zeros(()))
    return out.reshape(rewards.shape[:-1]).to(rewards.dtype)
