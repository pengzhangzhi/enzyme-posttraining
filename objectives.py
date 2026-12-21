"""Scientific-discovery objectives: per-sample marginal rewards.

Every objective maps a batch of sample rewards to a per-sample scalar
`g` ("marginal reward").  The training loop then uses

    weights = 1 + eta * minmax_norm(g)

so only this file changes between objectives.

Conventions
-----------
* All rewards are *maximised*.
* `rewards` is `[B, 2]` = (activity, expression).  Objectives that need a
  bounded scale (scalarisation, hypervolume) expect the *normalised*
  rewards produced by `rewards.RewardTable.normalize`, which live in
  [0, 1] with fixed min-max bounds.
* `minmax_norm` is invariant to positive affine rescaling of `g`, so the
  constant factor `N` in the theoretical marginal rewards is dropped, and
  raw-vs-normalised activity makes no difference for `mean_reward` /
  `best_of_n_reward`.
"""

from __future__ import annotations

import torch

__all__ = [
    "minmax_norm",
    "sample_reference_indices",
    "mean_reward",
    "best_of_n_reward",
    "scalarized_reward",
    "hypervolume_2d",
    "hypervolume_reward",
    "marginal_reward",
    "OBJECTIVES",
]


def minmax_norm(g: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Map `g` into [0, 1].  Constant input maps to all-zeros."""
    g_min = g.min()
    g_max = g.max()
    return (g - g_min) / (g_max - g_min + eps)


def sample_reference_indices(
    batch_size: int,
    num_groups: int,
    group_size: int,
    exclude_self: bool = True,
    device: torch.device | str = "cpu",
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Indices of random reference groups, sampled **with replacement**.

    Returns `[batch_size, num_groups, group_size]` of int64 indices into the
    batch.  With `exclude_self`, element `i` never references its own batch
    index -- but another independently generated sample carrying an
    identical mutation *is* allowed, which is what the estimator wants.
    """
    if group_size == 0:
        return torch.empty(
            (batch_size, num_groups, 0), dtype=torch.long, device=device
        )
    if exclude_self:
        if batch_size < 2:
            raise ValueError(
                "exclude_self requires batch_size >= 2, got "
                f"{batch_size}; a reference group cannot be formed."
            )
        # Sample from {0..B-2} then shift past the excluded index.
        u = torch.randint(
            batch_size - 1,
            (batch_size, num_groups, group_size),
            device=device,
            generator=generator,
        )
        self_idx = torch.arange(batch_size, device=device).view(-1, 1, 1)
        return u + (u >= self_idx).long()
    return torch.randint(
        batch_size,
        (batch_size, num_groups, group_size),
        device=device,
        generator=generator,
    )


# --------------------------------------------------------------------------
# 6.1  Expected reward maximisation
# --------------------------------------------------------------------------


def mean_reward(activity: torch.Tensor) -> torch.Tensor:
    """Marginal reward for maximising the expected reward: the reward itself."""
    return activity


# --------------------------------------------------------------------------
# 6.2  Best-of-N
# --------------------------------------------------------------------------


def best_of_n_reward(
    activity: torch.Tensor,
    N: int = 10,
    M: int = 32,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """E[max(0, r(x) - max r(reference group of N-1))].

    Estimated with `M` reference groups drawn from the current on-policy
    batch.  `N = 1` reduces exactly to `mean_reward`.
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if N == 1:
        return mean_reward(activity)

    B = activity.shape[0]
    ref_idx = sample_reference_indices(
        B, M, N - 1, exclude_self=True,
        device=activity.device, generator=generator,
    )
    ref_max = activity[ref_idx].max(dim=-1).values          # [B, M]
    improvement = (activity[:, None] - ref_max).clamp(min=0)  # [B, M]
    return improvement.mean(dim=-1)                          # [B]


# --------------------------------------------------------------------------
# 6.3  Scalarised multi-objective
# --------------------------------------------------------------------------


def scalarized_reward(
    activity_normalized: torch.Tensor,
    expression_normalized: torch.Tensor,
    alpha: float = 0.5,
) -> torch.Tensor:
    return alpha * activity_normalized + (1.0 - alpha) * expression_normalized


# --------------------------------------------------------------------------
# 6.4  Expected hypervolume
# --------------------------------------------------------------------------


def hypervolume_2d(
    points: torch.Tensor,
    reference_point: tuple[float, float] = (0.0, 0.0),
) -> torch.Tensor:
    """Exact 2-D hypervolume of `points` w.r.t. `reference_point`.

    `points` is `[..., K, 2]`; the result is `[...]`.  Both objectives are
    maximised, so the dominated region is the union of the axis-aligned
    boxes spanned by each point and the reference point.

    Derivation of the sweep: for a vertical line at x = t, the union
    reaches up to `max{y_i : x_i >= t}`.  Sorting by x descending, that
    height is the running max of y, so

        HV = sum_i (x_(i) - x_(i+1)) * cummax(y)_i ,   x_(K+1) = ref_x.

    Duplicate, dominated and identical points therefore contribute zero
    automatically, and `K = 0` gives zero.
    """
    if points.shape[-1] != 2:
        raise ValueError(f"expected last dim 2, got {points.shape[-1]}")
    K = points.shape[-2]
    if K == 0:
        return points.new_zeros(points.shape[:-2])

    ref = points.new_tensor(reference_point)
    shifted = (points - ref).clamp(min=0)     # points below ref contribute 0

    x, y = shifted[..., 0], shifted[..., 1]
    order = torch.argsort(x, dim=-1, descending=True)
    x = torch.gather(x, -1, order)
    y = torch.gather(y, -1, order)

    y_cummax = torch.cummax(y, dim=-1).values
    # widths: x_i - x_{i+1}, with a virtual x_{K+1} = 0 (already shifted).
    x_next = torch.cat([x[..., 1:], x.new_zeros(x.shape[:-1] + (1,))], dim=-1)
    return ((x - x_next) * y_cummax).sum(dim=-1)


def hypervolume_reward(
    rewards: torch.Tensor,
    N: int = 10,
    M: int = 32,
    reference_point: tuple[float, float] = (0.0, 0.0),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Expected hypervolume contribution of each candidate to a random
    reference group of `N - 1` current samples.

    `rewards` is `[B, 2]` of *normalised* rewards.  `N = 1` reduces to each
    candidate's individual hypervolume (activity x expression for
    reference point (0, 0)).
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    B = rewards.shape[0]

    if N == 1:
        return hypervolume_2d(rewards[:, None, :], reference_point)

    ref_idx = sample_reference_indices(
        B, M, N - 1, exclude_self=True,
        device=rewards.device, generator=generator,
    )
    S = rewards[ref_idx]                                  # [B, M, N-1, 2]
    before = hypervolume_2d(S, reference_point)           # [B, M]

    candidates = rewards[:, None, None, :].expand(B, M, 1, 2)
    after = hypervolume_2d(
        torch.cat([S, candidates], dim=-2), reference_point
    )                                                     # [B, M]
    return (after - before).clamp(min=0).mean(dim=-1)     # [B]


# --------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------

OBJECTIVES = (
    "mean_activity",
    "mean_expression",
    "best_of_n",
    "scalarized",
    "hypervolume",
)


def marginal_reward(
    rewards_normalized: torch.Tensor,
    objective: str,
    N: int = 10,
    M: int = 32,
    alpha: float = 0.5,
    reference_point: tuple[float, float] = (0.0, 0.0),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Single entry point used by `train.py`.

    `rewards_normalized` is `[B, 2]` = (activity, expression) in [0, 1]
    under the *fixed* min-max bounds of the reward table.
    """
    activity = rewards_normalized[:, 0]
    expression = rewards_normalized[:, 1]

    if objective == "mean_activity":
        return mean_reward(activity)
    if objective == "mean_expression":
        return mean_reward(expression)
    if objective == "best_of_n":
        return best_of_n_reward(activity, N=N, M=M, generator=generator)
    if objective == "scalarized":
        return scalarized_reward(activity, expression, alpha=alpha)
    if objective == "hypervolume":
        return hypervolume_reward(
            rewards_normalized, N=N, M=M,
            reference_point=reference_point, generator=generator,
        )
    raise ValueError(
        f"unknown objective {objective!r}; expected one of {OBJECTIVES}"
    )
