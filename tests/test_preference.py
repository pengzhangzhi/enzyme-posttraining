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


# ------------------------------------- the training objective (Experiment C)

def _pref_g(r, **kw):
    import objectives
    kw.setdefault("generator", torch.Generator().manual_seed(0))
    return objectives.preference_best_of_n_reward(r, **kw)


def test_training_reward_n1_is_equal_weight_scalarization():
    """`N = 1` leaves no selection, so the marginal reward is `E_alpha[s_alpha]`
    = the equal-weight scalarisation -- the training-time counterpart of the
    evaluation identity above."""
    r = torch.rand(64, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    g = _pref_g(r, N=1)
    assert torch.allclose(g, 0.5 * r[:, 0] + 0.5 * r[:, 1], atol=1e-12)


def test_training_reward_reduces_to_best_of_n_when_properties_coincide():
    """If both properties are the same column, every `s_alpha` is that column
    and the objective must collapse onto the existing best-of-N reward --
    with the *same* reference draws, so this is an exact equality."""
    import objectives
    r = torch.rand(48, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    same = torch.stack([r[:, 0], r[:, 0]], dim=1)
    a = objectives.preference_best_of_n_reward(
        same, N=10, M=16, generator=torch.Generator().manual_seed(11))
    b = objectives.best_of_n_reward(
        r[:, 0], N=10, M=16, generator=torch.Generator().manual_seed(11))
    assert torch.allclose(a, b, atol=1e-12)


def test_training_reward_is_non_negative_and_sparse():
    """It is an improvement over a reference maximum, so it is clamped at 0 and
    most samples should earn nothing -- the signature every best-of-N style
    reward in this project shares."""
    r = torch.rand(256, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(4))
    g = _pref_g(r, N=10, M=32)
    assert bool((g >= 0).all())
    assert 0.1 < float((g == 0).double().mean()) < 0.95


def test_training_reward_matches_a_direct_alpha_loop():
    """The vectorised preference axis must equal averaging `best_of_n_reward`
    over the same grid with the same reference groups."""
    import objectives
    r = torch.rand(40, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
    A, N, M = 8, 10, 16
    got = objectives.preference_best_of_n_reward(
        r, N=N, M=M, n_alpha=A, generator=torch.Generator().manual_seed(21))

    idx = objectives.sample_reference_indices(
        r.shape[0], M, N - 1, exclude_self=True, pool_size=r.shape[0],
        device=r.device, generator=torch.Generator().manual_seed(21))
    acc = torch.zeros(r.shape[0], dtype=torch.float64)
    for a in torch.linspace(0.0, 1.0, A, dtype=torch.float64):
        s = a * r[:, 0] + (1.0 - a) * r[:, 1]
        acc += (s[:, None] - s[idx].max(dim=-1).values).clamp(min=0).mean(-1)
    assert torch.allclose(got, acc / A, atol=1e-12)


def test_training_reward_honours_a_fixed_reference_pool():
    """A fixed reference pool must actually be used instead of the batch."""
    import objectives
    r = torch.rand(32, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
    weak = torch.zeros(64, 2, dtype=torch.float64)      # every reference is 0
    g = objectives.preference_best_of_n_reward(
        r, N=10, M=8, reference_rewards=weak,
        generator=torch.Generator().manual_seed(1))
    # Against an all-zero reference every sample improves by its own s_alpha.
    want = _pref_g(r, N=1)
    assert torch.allclose(g, want, atol=1e-12)


def test_training_reward_registered_and_dispatched():
    import objectives
    assert "preference_best_of_n" in objectives.OBJECTIVES
    r = torch.rand(32, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(8))
    a = objectives.marginal_reward(
        r, "preference_best_of_n", N=10, M=8,
        generator=torch.Generator().manual_seed(9))
    b = objectives.preference_best_of_n_reward(
        r, N=10, M=8, generator=torch.Generator().manual_seed(9))
    assert torch.allclose(a, b, atol=1e-12)


def test_training_reward_rejects_bad_arguments():
    import objectives
    r = torch.rand(8, 2, dtype=torch.float64)
    with pytest.raises(ValueError):
        objectives.preference_best_of_n_reward(r, N=0)
    with pytest.raises(ValueError):
        objectives.preference_best_of_n_reward(r, n_alpha=0)


# --------------------------------------------------------------------------
# The policy-gradient identity for the preference-averaged objective.
#
# These pin the result verified in scripts/pref_gradient_check.py: the
# marginal-improvement reward is not a heuristic, it is an exact ascent
# direction for J_N, with grad J_N = N * grad E_p[g].  The only error is
# alpha-grid discretisation, which vanishes as O(1/n_alpha).
# --------------------------------------------------------------------------

def _exact_pref_reward(p, r, N, n_alpha):
    """g(x) over the support with the reference pool integrated out exactly."""
    p = p.detach().double()
    alphas = torch.linspace(0.0, 1.0, n_alpha, dtype=torch.float64)
    g = torch.zeros(r.shape[0], dtype=torch.float64)
    for a in alphas:
        s = a * r[:, 0] + (1.0 - a) * r[:, 1]
        order = torch.argsort(s)
        s_sorted, p_sorted = s[order], p[order]
        cdf = torch.cumsum(p_sorted, 0)
        cdf_prev = torch.cat([cdf.new_zeros(1), cdf[:-1]])
        pm = cdf.pow(N - 1) - cdf_prev.pow(N - 1)
        diff = (s_sorted[:, None] - s_sorted[None, :]).clamp(min=0.0)
        g = g + (diff * pm[None, :]).sum(1)[torch.argsort(order)]
    return g / n_alpha


def _grad_pair(K, N, n_alpha, seed):
    torch.manual_seed(seed)
    logits = torch.randn(K, dtype=torch.float64, requires_grad=True)
    r = torch.rand(K, 2, dtype=torch.float64)
    p = torch.softmax(logits, 0)
    alphas, V = metrics.preference_curve_best_of_n(p, r, N=N, n_alpha=n_alpha)
    grad_j, = torch.autograd.grad(torch.trapezoid(V, alphas), logits,
                                  retain_graph=True)
    g = _exact_pref_reward(p, r, N=N, n_alpha=n_alpha)
    grad_g, = torch.autograd.grad((torch.softmax(logits, 0) * g).sum(), logits)
    return grad_g, grad_j


@pytest.mark.parametrize("N", [2, 5, 10])
def test_pref_reward_gradient_is_aligned_with_grad_j_n(N):
    """Ascending E_p[g] ascends J_N: the directions coincide."""
    for seed in range(3):
        grad_g, grad_j = _grad_pair(K=7, N=N, n_alpha=201, seed=seed)
        cos = torch.nn.functional.cosine_similarity(grad_g, grad_j, dim=0)
        assert float(cos) > 0.999, (N, seed, float(cos))


@pytest.mark.parametrize("N", [2, 5, 10])
def test_grad_j_n_equals_n_times_grad_expected_reward(N):
    """The scale factor relating the two gradients is exactly N."""
    for seed in range(3):
        grad_g, grad_j = _grad_pair(K=7, N=N, n_alpha=801, seed=seed)
        ratio = float(grad_j.norm() / grad_g.norm())
        assert abs(ratio - N) / N < 0.01, (N, seed, ratio)


def test_gradient_identity_residual_vanishes_with_alpha_grid():
    """The residual of grad J_N == N * grad E_p[g] is pure discretisation.

    Halving the grid step should roughly halve the residual; if the identity
    were only approximate the residual would instead plateau.
    """
    resid = []
    for n_alpha in (101, 201, 401, 801):
        grad_g, grad_j = _grad_pair(K=7, N=5, n_alpha=n_alpha, seed=0)
        resid.append(float((grad_j - 5 * grad_g).norm() / grad_j.norm()))
    assert resid == sorted(resid, reverse=True), resid
    # four-fold grid refinement must cut the residual by at least 4x
    assert resid[0] / resid[-1] > 4.0, resid
    assert resid[-1] < 2e-3, resid


def test_seed_discovery_refuses_runs_at_a_different_step(tmp_path, monkeypatch):
    """A longer-trained run must never be averaged into a seed mean.

    Regression test: `hv_eta60` was resumed to 2,000 steps while its seed
    replicates stayed at 500.  Exported distributions reflect a run's final
    step, so discovering seeds by glob alone silently mixed the two.
    """
    import scripts.preference_eval as pe

    def make(name, step):
        d = tmp_path / "results" / name
        d.mkdir(parents=True)
        (d / "mutation_distribution.csv").write_text("x\n")
        (d / "metrics.csv").write_text(f"step,loss\n0,1.0\n{step},0.5\n")

    make("arm", 2000)            # the resumed run -- must be excluded
    make("arm_seed42", 500)
    make("arm_seed43", 500)
    make("arm_seed44", 2000)     # a replicate that overran -- also excluded
    monkeypatch.setattr(pe, "ROOT", tmp_path)

    first, rest = pe.seed_runs("arm", step=500)
    assert first == "arm_seed42"
    assert rest == ["arm_seed43"]
    assert "arm" not in [first, *rest]
    assert "arm_seed44" not in rest

    # and the resumed run is findable when that IS the requested budget
    first2, rest2 = pe.seed_runs("arm", step=2000)
    assert first2 == "arm"
    assert rest2 == ["arm_seed44"]
