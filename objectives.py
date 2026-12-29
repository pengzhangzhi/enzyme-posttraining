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
    "worst_of_n_reward",
    "preference_best_of_n_reward",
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
    pool_size: int | None = None,
) -> torch.Tensor:
    """Indices of random reference groups, sampled **with replacement**.

    Returns `[batch_size, num_groups, group_size]` of int64 indices into a pool
    of `pool_size` elements (default: the batch itself).  With `exclude_self`,
    element `i` never references its own batch index -- but another
    independently generated sample carrying an identical mutation *is* allowed,
    which is what the estimator wants.  `exclude_self` is only meaningful when
    the pool *is* the batch, so it must not be combined with a `pool_size` that
    differs from `batch_size`.
    """
    if pool_size is None:
        pool_size = batch_size
    if exclude_self and pool_size != batch_size:
        raise ValueError(
            f"exclude_self=True needs the pool to be the batch, but got "
            f"pool_size={pool_size} != batch_size={batch_size}"
        )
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
        pool_size,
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
    reference_activity: torch.Tensor | None = None,
) -> torch.Tensor:
    """E[max(0, r(x) - max r(reference group of N-1))].

    Estimated with `M` reference groups of `N - 1` draws.  By default the
    references are the other members of the current on-policy batch, which is
    what makes the reward distribution-dependent.  Passing
    `reference_activity` (`[R]`, normalised) instead draws the groups from that
    fixed pool -- used by the fixed/periodic-reference ablation, where the
    reference distribution is deliberately *not* the current one.

    `N = 1` reduces exactly to `mean_reward` in both cases.
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if N == 1:
        return mean_reward(activity)

    B = activity.shape[0]
    if reference_activity is None:
        pool, exclude = activity, True
    else:
        pool, exclude = reference_activity, False
    ref_idx = sample_reference_indices(
        B, M, N - 1, exclude_self=exclude, pool_size=pool.shape[0],
        device=activity.device, generator=generator,
    )
    ref_max = pool[ref_idx].max(dim=-1).values              # [B, M]
    improvement = (activity[:, None] - ref_max).clamp(min=0)  # [B, M]
    return improvement.mean(dim=-1)                          # [B]


def worst_of_n_reward(
    activity: torch.Tensor,
    N: int = 10,
    M: int = 32,
    generator: torch.Generator | None = None,
    reference_activity: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expected change in the minimum from adding each candidate to N-1 draws."""
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if N == 1:
        return mean_reward(activity)
    B = activity.shape[0]
    if reference_activity is None:
        pool, exclude = activity, True
    else:
        pool, exclude = reference_activity, False
    ref_idx = sample_reference_indices(
        B, M, N - 1, exclude_self=exclude, pool_size=pool.shape[0],
        device=activity.device, generator=generator,
    )
    ref_min = pool[ref_idx].min(dim=-1).values
    return (activity[:, None] - ref_min).clamp(max=0).mean(dim=-1)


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
    reference_rewards: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expected hypervolume contribution of each candidate to a random
    reference group of `N - 1` samples.

    `rewards` is `[B, 2]` of *normalised* rewards.  By default the reference
    group is drawn from the current batch, so a candidate's value depends on
    what the generator is already producing.  `reference_rewards` (`[R, 2]`)
    overrides that with a fixed pool -- see `best_of_n_reward`.

    `N = 1` reduces to each candidate's individual hypervolume (activity x
    expression for reference point (0, 0)).
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    B = rewards.shape[0]

    if N == 1:
        return hypervolume_2d(rewards[:, None, :], reference_point)

    if reference_rewards is None:
        pool, exclude = rewards, True
    else:
        pool, exclude = reference_rewards, False
    ref_idx = sample_reference_indices(
        B, M, N - 1, exclude_self=exclude, pool_size=pool.shape[0],
        device=rewards.device, generator=generator,
    )
    S = pool[ref_idx]                                     # [B, M, N-1, 2]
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
    "worst_of_n",
    "scalarized",
    "hypervolume",
    "preference_best_of_n",
)



# --------------------------------------------------------------------------
# 6.5  Preference-averaged best-of-N (Experiment C's training objective)
# --------------------------------------------------------------------------


def preference_best_of_n_reward(
    rewards_normalized: torch.Tensor,
    N: int = 10,
    M: int = 32,
    n_alpha: int = 16,
    generator: torch.Generator | None = None,
    reference_rewards: torch.Tensor | None = None,
) -> torch.Tensor:
    """Marginal reward for `J_N(p) = E_{alpha~U(0,1)} E[max_i s_alpha(X_i)]`.

    A sample's marginal contribution is its best-of-N improvement over a
    reference group, averaged over the unknown downstream preference:

        g(x) = E_alpha[ max(0, s_alpha(x) - max s_alpha(reference of N-1)) ]

    where `s_alpha = alpha * activity + (1 - alpha) * expression` on the fixed
    normalised scale. This is exactly `best_of_n_reward` with an extra
    preference axis, and it reduces to it when both properties coincide.

    Two deliberate choices:

    * The preference grid is **deterministic and uniform** on [0, 1], not
      sampled. `alpha` is uncertainty to average over, not a source of
      exploration, so sampling it would only add variance to an expectation we
      can take in closed form over the grid. `n_alpha = 16` matches the
      trapezoid error on these landscapes to well below batch noise.
    * The **same reference groups are reused across preferences** (common
      random numbers). The quantity is a difference across alpha of the same
      pool, so sharing the draws removes the dominant variance term and costs
      nothing -- the reference pool is not itself preference-dependent.

    `N = 1` reduces to `E_alpha[s_alpha]`, the equal-weight scalarisation,
    which is the training-time counterpart of the identity verified in
    `tests/test_preference.py`.
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if n_alpha < 1:
        raise ValueError(f"n_alpha must be >= 1, got {n_alpha}")

    r = rewards_normalized
    # Grid of preferences, endpoints included: [A, 1]
    alphas = torch.linspace(0.0, 1.0, n_alpha, dtype=r.dtype,
                            device=r.device)[:, None]
    s = alphas * r[None, :, 0] + (1.0 - alphas) * r[None, :, 1]     # [A, B]

    if N == 1:
        return s.mean(dim=0)                                        # [B]

    B = r.shape[0]
    if reference_rewards is None:
        pool_s, exclude, R = s, True, B
    else:
        ref = reference_rewards
        pool_s = alphas * ref[None, :, 0] + (1.0 - alphas) * ref[None, :, 1]
        exclude, R = False, ref.shape[0]

    ref_idx = sample_reference_indices(
        B, M, N - 1, exclude_self=exclude, pool_size=R,
        device=r.device, generator=generator,
    )                                                               # [B, M, N-1]
    # Gather the same groups for every preference: [A, B, M, N-1] -> [A, B, M]
    ref_max = pool_s[:, ref_idx].max(dim=-1).values
    improvement = (s[:, :, None] - ref_max).clamp(min=0)            # [A, B, M]
    return improvement.mean(dim=(0, 2))                             # [B]



def marginal_reward(
    rewards_normalized: torch.Tensor,
    objective: str,
    N: int = 10,
    M: int = 32,
    alpha: float = 0.5,
    reference_point: tuple[float, float] = (0.0, 0.0),
    generator: torch.Generator | None = None,
    reference_rewards: torch.Tensor | None = None,
    n_alpha: int = 16,
) -> torch.Tensor:
    """Single entry point used by `train.py`.

    `rewards_normalized` is `[B, 2]` = (activity, expression) in [0, 1]
    under the *fixed* min-max bounds of the reward table.

    `reference_rewards` (`[R, 2]`, same normalisation) replaces the current
    batch as the reference pool for the two distribution-dependent objectives.
    It is ignored by `mean_*` and `scalarized`, which have no reference group.
    """
    activity = rewards_normalized[:, 0]
    expression = rewards_normalized[:, 1]

    if objective == "mean_activity":
        return mean_reward(activity)
    if objective == "mean_expression":
        return mean_reward(expression)
    if objective == "best_of_n":
        return best_of_n_reward(
            activity, N=N, M=M, generator=generator,
            reference_activity=(None if reference_rewards is None
                                else reference_rewards[:, 0]),
        )
    if objective == "worst_of_n":
        return worst_of_n_reward(
            activity, N=N, M=M, generator=generator,
            reference_activity=(None if reference_rewards is None
                                else reference_rewards[:, 0]),
        )
    if objective == "scalarized":
        return scalarized_reward(activity, expression, alpha=alpha)
    if objective == "hypervolume":
        return hypervolume_reward(
            rewards_normalized, N=N, M=M,
            reference_point=reference_point, generator=generator,
            reference_rewards=reference_rewards,
        )
    if objective == "preference_best_of_n":
        return preference_best_of_n_reward(
            rewards_normalized, N=N, M=M, n_alpha=n_alpha,
            generator=generator, reference_rewards=reference_rewards,
        )
    raise ValueError(
        f"unknown objective {objective!r}; expected one of {OBJECTIVES}"
    )
