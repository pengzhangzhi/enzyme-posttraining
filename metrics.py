"""Distribution-level evaluation over the enumerated 19L mutation space.

Because the search space is tiny, most "expected" quantities are computed
*exactly* from the enumerated distribution `p(position, aa)` rather than
estimated by sampling -- which is what makes these numbers line up with
the distribution-level theory.

Everything here takes flattened `[K]` tensors (`K = L * 20`, wild-type
entries carrying probability exactly 0) and works in float64.
"""

from __future__ import annotations

import math

import torch

__all__ = [
    "flatten",
    "expected_reward",
    "exact_expected_max",
    "exact_expected_min",
    "reward_quantile",
    "discovery_probability",
    "expected_hypervolume_mc",
    "exact_expected_hypervolume",
    "exact_expected_hypervolume_multi",
    "preference_grid",
    "preference_scalarized_values",
    "preference_curve_best_of_n",
    "preference_averaged_best_of_n",
    "entropy_metrics",
    "expected_unique_mutations",
    "amino_acid_frequencies",
    "position_entropy",
]


def flatten(x: torch.Tensor) -> torch.Tensor:
    """`[L, 20, ...] -> [L*20, ...]`."""
    return x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])


# --------------------------------------------------------------------- 9.2


def expected_reward(probs: torch.Tensor, values: torch.Tensor) -> float:
    """`E[R]` under the generative distribution.  Both `[K]` (or `[K, D]`)."""
    if values.dim() == 1:
        return float((probs.double() * values.double()).sum())
    return (probs.double()[:, None] * values.double()).sum(dim=0).tolist()


# --------------------------------------------------------------------- 9.3


def exact_expected_max(
    probs: torch.Tensor, values: torch.Tensor, N: int
) -> float:
    """Exact `E[max_i R(X_i)]` for `N` i.i.d. draws.

    Uses `P(max <= r) = F(r)^N`:

        E[max] = sum_i r_(i) * ( F(r_(i))^N - F(r_(i-1))^N )

    over values sorted ascending.  Ties telescope correctly, and
    zero-probability entries contribute exactly zero.
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    p = probs.double().flatten()
    r = values.double().flatten()
    order = torch.argsort(r)
    r, p = r[order], p[order]

    cdf = p.cumsum(0)
    cdf = cdf / cdf[-1]                      # guard against 1e-16 drift
    cdf_prev = torch.cat([cdf.new_zeros(1), cdf[:-1]])
    return float((r * (cdf.pow(N) - cdf_prev.pow(N))).sum())


def exact_expected_min(
    probs: torch.Tensor, values: torch.Tensor, N: int
) -> float:
    """Exact expected minimum of N independent draws from an enumerated law."""
    return -exact_expected_max(probs, -values, N)


def reward_quantile(probs: torch.Tensor, values: torch.Tensor, q: float) -> float:
    """Probability-weighted quantile of the reward distribution."""
    p = probs.double().flatten()
    r = values.double().flatten()
    order = torch.argsort(r)
    r, p = r[order], p[order]
    cdf = (p.cumsum(0) / p.sum())
    idx = int(torch.searchsorted(
        cdf, torch.tensor(q, dtype=torch.float64, device=cdf.device)
    ))
    return float(r[min(idx, r.numel() - 1)])


# --------------------------------------------------------------------- 9.4


def discovery_probability(
    probs: torch.Tensor, values: torch.Tensor, threshold: float, N: int
) -> tuple[float, float]:
    """`(per-sample success probability, 1 - (1 - p)^N)`."""
    p_success = float(probs.double()[values.double() >= threshold].sum())
    return p_success, 1.0 - (1.0 - p_success) ** N


def joint_threshold_probability(
    probs: torch.Tensor,
    activity: torch.Tensor,
    expression: torch.Tensor,
    activity_threshold: float,
    expression_threshold: float,
    N: int,
) -> tuple[float, float]:
    """Probability of jointly exceeding both thresholds."""
    hit = (activity.double() >= activity_threshold) & (
        expression.double() >= expression_threshold
    )
    p_success = float(probs.double()[hit].sum())
    return p_success, 1.0 - (1.0 - p_success) ** N


# --------------------------------------------------------------------- 9.5


def _common_uniforms(n_groups: int, N: int, seed: int, device) -> torch.Tensor:
    """Common random numbers: the *same* uniforms for every model."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.rand((n_groups, N), generator=g, dtype=torch.float64).to(device)


def expected_hypervolume_mc(
    probs: torch.Tensor,
    rewards: torch.Tensor,
    N: int,
    n_groups: int = 10_000,
    seed: int = 12345,
    reference_point: tuple[float, float] = (0.0, 0.0),
    chunk: int = 2048,
) -> float:
    """Monte-Carlo `E[HV(X_1..X_N)]` with common random numbers.

    Groups are drawn by inverse-transform sampling from the *fixed*
    flattened index ordering, using uniforms that depend only on
    `(seed, n_groups, N)`.  Two models evaluated with the same seed
    therefore share randomness, which removes most of the comparison
    variance.
    """
    from objectives import hypervolume_2d

    p = probs.double().flatten()
    cdf = p.cumsum(0)
    cdf = cdf / cdf[-1]
    u = _common_uniforms(n_groups, N, seed, p.device)

    total = 0.0
    for start in range(0, n_groups, chunk):
        idx = torch.searchsorted(cdf, u[start : start + chunk].reshape(-1))
        idx = idx.clamp(max=p.numel() - 1).reshape(-1, N)
        pts = rewards.double()[idx]                      # [chunk, N, 2]
        total += float(hypervolume_2d(pts, reference_point).sum())
    return total / n_groups


def exact_expected_hypervolume_multi(
    probs: torch.Tensor,
    rewards: torch.Tensor,
    n_values: list[int] | tuple[int, ...],
    reference_point: tuple[float, float] = (0.0, 0.0),
    max_cells: int = 120_000_000,
) -> dict[int, float] | None:
    """`exact_expected_hypervolume` for several `N`, building the grid once.

    The survival grid `S` does not depend on `N`, so evaluating a whole
    budget sweep costs barely more than a single `N`.
    """
    p = probs.double().flatten()
    r = rewards.double().reshape(-1, 2)
    keep = (p > 0) & (r[:, 0] > reference_point[0]) & (r[:, 1] > reference_point[1])
    p, r = p[keep], r[keep]
    if p.numel() == 0:
        return {int(N): 0.0 for N in n_values}

    xs, xi = torch.unique(r[:, 0], return_inverse=True)   # ascending
    ys, yi = torch.unique(r[:, 1], return_inverse=True)
    A, B = xs.numel(), ys.numel()
    if A * B > max_cells:
        return None

    P = torch.zeros((A, B), dtype=torch.float64, device=p.device)
    P.index_put_((xi, yi), p, accumulate=True)

    # S[a, b] = sum_{a' >= a, b' >= b} P[a', b']  (2-D suffix sum).
    S = P.flip(0).cumsum(0).flip(0)
    S = S.flip(1).cumsum(1).flip(1)
    S = S.clamp(0.0, 1.0)
    del P

    dx = xs - torch.cat([xs.new_tensor([reference_point[0]]), xs[:-1]])
    dy = ys - torch.cat([ys.new_tensor([reference_point[1]]), ys[:-1]])
    area = dx[:, None] * dy[None, :]
    one_minus_S = 1.0 - S

    return {
        int(N): float((area * (1.0 - one_minus_S.pow(int(N)))).sum())
        for N in n_values
    }


def exact_expected_hypervolume(
    probs: torch.Tensor,
    rewards: torch.Tensor,
    N: int,
    reference_point: tuple[float, float] = (0.0, 0.0),
    max_cells: int = 120_000_000,
) -> float | None:
    """Exact `E[HV]` for the finite 2-D landscape (optional, section 9.5).

    A point `(x, y)` of the objective plane is dominated by a group of `N`
    i.i.d. draws with probability `1 - (1 - S(x, y))^N`, where
    `S(x, y) = P(X >= x and Y >= y)`.  Integrating that over the plane:

        E[HV] = sum_{a,b} dx_a * dy_b * (1 - (1 - S_ab)^N)

    on the grid of distinct support values, since `S` is piecewise constant
    there.  Returns `None` if the grid would exceed `max_cells`.
    """
    p = probs.double().flatten()
    r = rewards.double().reshape(-1, 2)
    keep = (p > 0) & (r[:, 0] > reference_point[0]) & (r[:, 1] > reference_point[1])
    p, r = p[keep], r[keep]
    if p.numel() == 0:
        return 0.0

    xs, xi = torch.unique(r[:, 0], return_inverse=True)   # ascending
    ys, yi = torch.unique(r[:, 1], return_inverse=True)
    A, B = xs.numel(), ys.numel()
    if A * B > max_cells:
        return None

    # Probability mass per grid node.
    P = torch.zeros((A, B), dtype=torch.float64, device=p.device)
    P.index_put_((xi, yi), p, accumulate=True)

    # S[a, b] = sum_{a' >= a, b' >= b} P[a', b']  (2-D suffix sum).
    S = P.flip(0).cumsum(0).flip(0)
    S = S.flip(1).cumsum(1).flip(1)
    S = S.clamp(0.0, 1.0)

    dx = xs - torch.cat([xs.new_tensor([reference_point[0]]), xs[:-1]])
    dy = ys - torch.cat([ys.new_tensor([reference_point[1]]), ys[:-1]])

    dominated = 1.0 - (1.0 - S).pow(N)
    return float((dx[:, None] * dy[None, :] * dominated).sum())


# ------------------------------------------------- preference-averaged BoN


def preference_grid(n_alpha: int = 101, device=None) -> torch.Tensor:
    """`n_alpha` equally spaced preferences on the closed interval [0, 1].

    The default 101 gives alpha = 0.00, 0.01, ..., 1.00.  Endpoints are
    included because they are the interpretable extremes (one property only),
    which is also why the integral below is a trapezoid rather than a midpoint
    rule.
    """
    if n_alpha < 2:
        raise ValueError(f"n_alpha must be >= 2, got {n_alpha}")
    return torch.linspace(0.0, 1.0, n_alpha, dtype=torch.float64, device=device)


def preference_scalarized_values(
    rewards_normalized: torch.Tensor, alphas: torch.Tensor
) -> torch.Tensor:
    """`s_alpha(x) = alpha * R1(x) + (1 - alpha) * R2(x)` -> `[A, K]`.

    `rewards_normalized` is `[K, 2]` = (activity, expression) on the *fixed*
    table-wide min-max scale, so alpha = 1 is activity-only and alpha = 0 is
    expression-only.  Using the shared normalisation is what makes a single
    alpha mean the same thing for every method.
    """
    r = rewards_normalized.double().reshape(-1, 2)
    a = alphas.double().reshape(-1, 1)
    return a * r[None, :, 0] + (1.0 - a) * r[None, :, 1]


def preference_curve_best_of_n(
    probs: torch.Tensor,
    rewards_normalized: torch.Tensor,
    N: int,
    alphas: torch.Tensor | None = None,
    n_alpha: int = 101,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The preference-performance curve `V_N(alpha) = E[max_i s_alpha(X_i)]`.

    Returns `(alphas, V)`, both `[A]`.  Each point is the same exact
    computation `exact_expected_max` performs -- `E[max] = sum_i s_(i) *
    (F_i^N - F_{i-1}^N)` over values sorted ascending -- just evaluated for
    every alpha at once, since the sort order is the only thing that changes
    with alpha.
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    p = probs.double().flatten()
    if alphas is None:
        alphas = preference_grid(n_alpha, device=p.device)
    alphas = alphas.double().flatten()

    s = preference_scalarized_values(rewards_normalized, alphas)   # [A, K]
    s_sorted, order = torch.sort(s, dim=1)
    p_sorted = p[order]                                            # [A, K]

    cdf = p_sorted.cumsum(1)
    cdf = cdf / cdf[:, -1:]                  # guard against 1e-16 drift
    cdf_prev = torch.cat([cdf.new_zeros(cdf.shape[0], 1), cdf[:, :-1]], dim=1)
    V = (s_sorted * (cdf.pow(N) - cdf_prev.pow(N))).sum(dim=1)
    return alphas, V


def preference_averaged_best_of_n(
    probs: torch.Tensor,
    rewards_normalized: torch.Tensor,
    N: int,
    n_alpha: int = 101,
    alphas: torch.Tensor | None = None,
) -> dict:
    """Preference-Averaged Best-of-N: `J_N(p) = E_{alpha~U(0,1)}[V_N(alpha)]`.

    The downstream user screens `N` candidates drawn from `p`, *then* reveals a
    preference alpha and keeps the best candidate under `s_alpha`.  Alpha is
    uncertainty about that preference, not a knob: the candidate distribution
    is fixed before it is revealed, so the objective averages over it rather
    than optimising it.

    Returns the integral along with the curve and the worst-case preference,
    because a high average can hide a weak alpha and the two are different
    claims about robustness.
    """
    alphas, V = preference_curve_best_of_n(
        probs, rewards_normalized, N, alphas=alphas, n_alpha=n_alpha
    )
    # Uniform alpha, so the integral over [0, 1] *is* the expectation.
    j = float(torch.trapezoid(V, alphas))
    worst = int(torch.argmin(V))
    return {
        "preference_averaged_best_of_n": j,
        "worst_case_utility": float(V[worst]),
        "worst_case_alpha": float(alphas[worst]),
        "alphas": alphas.tolist(),
        "curve": V.tolist(),
        "N": int(N),
        "n_alpha": int(alphas.numel()),
    }


# --------------------------------------------------------------------- 9.6


def entropy_metrics(probs_cond: torch.Tensor) -> dict:
    """Diversity of the learned substitution distribution.

    `probs_cond` is `[L, 20]` conditional `p(aa | position)`.  The position
    marginal is uniform *by construction*, so uniform position coverage is
    not evidence of learned diversity and is reported only as the fixed
    `log L` term.
    """
    p = probs_cond.double()
    L = p.shape[0]
    safe = torch.where(p > 0, p, torch.ones_like(p))
    cond_ent = -(p * safe.log()).sum(dim=-1)              # [L] nats
    mean_cond = float(cond_ent.mean())
    joint_ent = math.log(L) + mean_cond                   # H(pos) + E[H(aa|pos)]
    return {
        "joint_entropy_nats": joint_ent,
        "mean_conditional_entropy_nats": mean_cond,
        "position_entropy_nats": math.log(L),
        "effective_support_size": math.exp(joint_ent),
        "effective_aa_per_position": math.exp(mean_cond),
        "min_conditional_entropy_nats": float(cond_ent.min()),
        "max_conditional_entropy_nats": float(cond_ent.max()),
    }


def position_entropy(probs_cond: torch.Tensor) -> torch.Tensor:
    """Per-position conditional amino-acid entropy `[L]`, in nats."""
    p = probs_cond.double()
    safe = torch.where(p > 0, p, torch.ones_like(p))
    return -(p * safe.log()).sum(dim=-1)


def expected_unique_mutations(probs: torch.Tensor, N: int) -> float:
    """`E[#distinct mutations]` among `N` i.i.d. draws."""
    p = probs.double().flatten()
    return float((1.0 - (1.0 - p).pow(N)).sum())


def amino_acid_frequencies(probs_joint: torch.Tensor) -> torch.Tensor:
    """Marginal probability of proposing each amino acid, `[20]`."""
    return probs_joint.double().sum(dim=0)
