"""Validation of the Preference-Averaged Best-of-N objective.

Each test is one of the identities the experiment brief asks to verify. They
are properties of the estimator, not of any trained model, so they run on small
abstract categorical examples where ground truth is available independently.
"""
import math

import pytest
import torch

import metrics


def _rand_case(K=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    p = torch.rand(K, generator=g, dtype=torch.float64)
    p = p / p.sum()
    r = torch.rand(K, 2, generator=g, dtype=torch.float64)
    return p, r


# ---------------------------------------------------------------- identity 1

def test_n1_reduces_to_equal_weight_expected_scalarization():
    """At N = 1 there is no selection, so the max drops out and uniform alpha
    averages the two properties with weight 1/2 each:

        J_1(p) = E_alpha E[s_alpha] = E[0.5 R1 + 0.5 R2]
    """
    for seed in range(4):
        p, r = _rand_case(seed=seed)
        j = metrics.preference_averaged_best_of_n(p, r, N=1, n_alpha=101)
        equal_weight = 0.5 * r[:, 0] + 0.5 * r[:, 1]
        want = float((p * equal_weight).sum())
        assert j["preference_averaged_best_of_n"] == pytest.approx(want, abs=1e-12)


def test_n1_curve_is_affine_in_alpha():
    """A stronger form of the same fact: V_1(alpha) is exactly linear."""
    p, r = _rand_case(seed=7)
    alphas, V = metrics.preference_curve_best_of_n(p, r, N=1, n_alpha=51)
    e1 = float((p * r[:, 0]).sum())
    e2 = float((p * r[:, 1]).sum())
    want = alphas * e1 + (1.0 - alphas) * e2
    assert torch.allclose(V, want, atol=1e-12)


# ---------------------------------------------------------------- identity 2

def test_identical_properties_reduce_to_ordinary_best_of_n():
    """If R1 = R2 then s_alpha = R1 for every alpha, so the whole curve is flat
    at the ordinary best-of-N value and the average equals it."""
    p, r = _rand_case(seed=11)
    same = torch.stack([r[:, 0], r[:, 0]], dim=1)
    for N in (1, 2, 5, 10, 50):
        out = metrics.preference_averaged_best_of_n(p, same, N=N, n_alpha=101)
        want = metrics.exact_expected_max(p, r[:, 0], N)
        assert out["preference_averaged_best_of_n"] == pytest.approx(want, abs=1e-12)
        assert out["worst_case_utility"] == pytest.approx(want, abs=1e-12)
        curve = torch.tensor(out["curve"])
        assert float(curve.max() - curve.min()) < 1e-12      # genuinely flat


# ---------------------------------------------------------------- identity 3

def test_monotone_non_decreasing_in_n():
    """A larger screening budget cannot hurt: V_N(alpha) is non-decreasing in N
    pointwise, hence so is the integral."""
    for seed in range(3):
        p, r = _rand_case(seed=seed + 20)
        prev_curve = None
        vals = []
        for N in (1, 2, 3, 5, 10, 20, 50, 100):
            out = metrics.preference_averaged_best_of_n(p, r, N=N, n_alpha=41)
            vals.append(out["preference_averaged_best_of_n"])
            curve = torch.tensor(out["curve"])
            if prev_curve is not None:
                assert bool((curve >= prev_curve - 1e-12).all())   # pointwise
            prev_curve = curve
        assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:])), vals


def test_bounded_above_by_best_attainable_scalarization():
    """E[max] can never exceed the best candidate under each preference."""
    p, r = _rand_case(seed=33)
    alphas, V = metrics.preference_curve_best_of_n(p, r, N=1000, n_alpha=21)
    s = metrics.preference_scalarized_values(r, alphas)
    assert bool((V <= s.max(dim=1).values + 1e-12).all())


# ---------------------------------------------------------------- identity 4

def test_portfolio_beats_any_single_candidate():
    """For a fixed candidate set, averaging the *best under each preference*
    beats committing to one candidate and averaging its utility:

        E_alpha[max_i s_alpha(x_i)] >= max_i E_alpha[s_alpha(x_i)]

    This is E[max] >= max E, and it is the whole reason a diverse pool has
    value under unknown preferences. Verified on explicit finite sets rather
    than on a distribution, because that is the claim's natural setting.
    """
    g = torch.Generator().manual_seed(5)
    alphas = metrics.preference_grid(201)
    strict_cases = 0
    for trial in range(25):
        cand = torch.rand(6, 2, generator=g, dtype=torch.float64)
        s = metrics.preference_scalarized_values(cand, alphas)      # [A, 6]
        pool = float(torch.trapezoid(s.max(dim=1).values, alphas))
        best_single = float(torch.trapezoid(s, alphas, dim=0).max())
        assert pool >= best_single - 1e-12, (trial, pool, best_single)
        if pool > best_single + 1e-9:
            strict_cases += 1
    # With random candidates the inequality should usually be strict, which is
    # what makes it informative rather than a tautology on degenerate inputs.
    assert strict_cases >= 20, strict_cases


def test_portfolio_equality_when_one_candidate_dominates():
    """The bound is tight exactly when a single candidate is best for every
    preference, i.e. when the pool offers nothing complementary."""
    alphas = metrics.preference_grid(101)
    cand = torch.tensor([[0.9, 0.9], [0.2, 0.3], [0.1, 0.4]], dtype=torch.float64)
    s = metrics.preference_scalarized_values(cand, alphas)
    pool = float(torch.trapezoid(s.max(dim=1).values, alphas))
    best_single = float(torch.trapezoid(s, alphas, dim=0).max())
    assert pool == pytest.approx(best_single, abs=1e-12)


# ---------------------------------------------------------------- identity 5

def test_integration_converges_as_grid_refines():
    """Trapezoid on a smooth-enough curve: refining the grid must converge, and
    the residual must shrink rather than wander."""
    p, r = _rand_case(K=60, seed=41)
    ref = metrics.preference_averaged_best_of_n(
        p, r, N=10, n_alpha=20001)["preference_averaged_best_of_n"]
    errs = []
    for n_alpha in (11, 21, 41, 81, 161, 321):
        j = metrics.preference_averaged_best_of_n(
            p, r, N=10, n_alpha=n_alpha)["preference_averaged_best_of_n"]
        errs.append(abs(j - ref))
    assert all(b <= a + 1e-15 for a, b in zip(errs, errs[1:])), errs
    assert errs[-1] < 1e-5, errs
    # The 101-point grid the experiment actually uses is already converged to
    # far below the run-to-run noise of any trained model.
    j101 = metrics.preference_averaged_best_of_n(
        p, r, N=10, n_alpha=101)["preference_averaged_best_of_n"]
    assert abs(j101 - ref) < 1e-5


# ---------------------------------------------------------------- identity 6

def test_exact_agrees_with_monte_carlo():
    """The exact expectation must match sampling on a small categorical case."""
    torch.manual_seed(0)
    K, N = 12, 10
    p, r = _rand_case(K=K, seed=99)
    alphas = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    _, V = metrics.preference_curve_best_of_n(p, r, N=N, alphas=alphas)

    T = 400_000
    idx = torch.multinomial(p, T * N, replacement=True).reshape(T, N)
    s = metrics.preference_scalarized_values(r, alphas)              # [A, K]
    mc = s[:, idx].max(dim=2).values.mean(dim=1)                    # [A]
    # Standard error of a mean of T draws of a bounded quantity.
    se = s[:, idx].max(dim=2).values.std(dim=1) / math.sqrt(T)
    assert bool((V - mc).abs().max() < 5.0 * se.max() + 1e-4), (V, mc, se)


def test_exact_agrees_with_monte_carlo_on_the_integral():
    """Same check on the integrated objective, where errors could accumulate."""
    p, r = _rand_case(K=10, seed=123)
    torch.manual_seed(1)
    out = metrics.preference_averaged_best_of_n(p, r, N=5, n_alpha=101)
    alphas = torch.tensor(out["alphas"], dtype=torch.float64)
    T = 200_000
    idx = torch.multinomial(p, T * 5, replacement=True).reshape(T, 5)
    s = metrics.preference_scalarized_values(r, alphas)
    mc_curve = s[:, idx].max(dim=2).values.mean(dim=1)
    mc_j = float(torch.trapezoid(mc_curve, alphas))
    assert out["preference_averaged_best_of_n"] == pytest.approx(mc_j, abs=3e-3)


# ---------------------------------------------------------- implementation

def test_curve_matches_exact_expected_max_pointwise():
    """The vectorised curve must equal the existing scalar implementation it
    reuses, alpha by alpha -- otherwise the speedup is a reimplementation."""
    p, r = _rand_case(K=55, seed=314)
    alphas = metrics.preference_grid(13)
    _, V = metrics.preference_curve_best_of_n(p, r, N=10, alphas=alphas)
    for i, a in enumerate(alphas.tolist()):
        s = a * r[:, 0] + (1.0 - a) * r[:, 1]
        assert float(V[i]) == pytest.approx(
            metrics.exact_expected_max(p, s, 10), abs=1e-12)


def test_zero_probability_entries_are_ignored():
    """Wild-type entries carry probability exactly 0 and must not contribute,
    however extreme their reward -- the real tables are full of them."""
    p = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64)
    r = torch.tensor([[0.2, 0.3], [0.4, 0.1], [99.0, 99.0]], dtype=torch.float64)
    out = metrics.preference_averaged_best_of_n(p, r, N=10, n_alpha=21)
    p2, r2 = p[:2], r[:2]
    want = metrics.preference_averaged_best_of_n(p2, r2, N=10, n_alpha=21)
    assert out["preference_averaged_best_of_n"] == pytest.approx(
        want["preference_averaged_best_of_n"], abs=1e-12)


def test_rejects_bad_arguments():
    p, r = _rand_case(seed=1)
    with pytest.raises(ValueError):
        metrics.preference_averaged_best_of_n(p, r, N=0)
    with pytest.raises(ValueError):
        metrics.preference_grid(1)
