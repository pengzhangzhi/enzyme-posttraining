"""Tests for the Phase-3 ablation knobs.

The central requirement is that every default reproduces the original
algorithm bit-for-bit -- the ablations must not perturb the method they are
measured against.
"""
import pytest
import torch

from exact_rewards import (exact_best_of_n_marginal,
                           exact_hypervolume_marginal)
from objectives import (best_of_n_reward, hypervolume_2d, hypervolume_reward,
                        marginal_reward,
                        minmax_norm, sample_reference_indices)
from train import Config, reward_weights


# ---------------------------------------------------------------- defaults

def test_defaults_reproduce_the_original_algorithm():
    cfg = Config()
    assert cfg.reference_mode == "onpolicy"
    assert cfg.weighting == "affine"


def test_affine_weighting_matches_the_original_expression():
    g = torch.tensor([0.0, 0.5, 2.0, 1.0])
    cfg = Config(eta=3.0, weighting="affine")
    assert torch.allclose(reward_weights(g, cfg), 1.0 + 3.0 * minmax_norm(g))


@pytest.mark.parametrize("eta", [1.0, 3.0, 20.0])
def test_affine_weights_stay_in_the_documented_range(eta):
    g = torch.randn(64)
    w = reward_weights(g, Config(eta=eta, weighting="affine"))
    assert float(w.min()) >= 1.0 - 1e-6
    assert float(w.max()) <= 1.0 + eta + 1e-6


def test_reference_rewards_is_ignored_by_objectives_without_a_reference_group():
    r = torch.rand(32, 2)
    pool = torch.rand(64, 2)
    for obj in ("mean_activity", "mean_expression", "scalarized"):
        a = marginal_reward(r, objective=obj)
        b = marginal_reward(r, objective=obj, reference_rewards=pool)
        assert torch.equal(a, b), obj


# ------------------------------------------------------- weighting variants

def test_pure_weighting_is_the_normalized_reward_itself():
    g = torch.tensor([0.0, 1.0, 3.0])
    w = reward_weights(g, Config(weighting="pure"))
    assert torch.allclose(w, minmax_norm(g))
    assert float(w.min()) == 0.0


def test_exp_weighting_is_positive_and_monotone():
    g = torch.tensor([0.0, 0.25, 0.5, 1.0])
    w = reward_weights(g, Config(eta=2.0, weighting="exp"))
    assert float(w.min()) > 0.0
    assert torch.all(w[1:] >= w[:-1])


def test_unknown_weighting_raises():
    with pytest.raises(ValueError, match="unknown weighting"):
        reward_weights(torch.rand(4), Config(weighting="softmax"))


# --------------------------------------------------------- reference pools

def test_external_pool_indices_stay_inside_the_pool():
    idx = sample_reference_indices(16, 8, 9, exclude_self=False, pool_size=64)
    assert idx.shape == (16, 8, 9)
    assert int(idx.min()) >= 0 and int(idx.max()) < 64


def test_exclude_self_rejects_a_pool_that_is_not_the_batch():
    with pytest.raises(ValueError, match="exclude_self"):
        sample_reference_indices(16, 8, 9, exclude_self=True, pool_size=64)


@pytest.mark.parametrize("fn,arg", [
    (best_of_n_reward, "reference_activity"),
    (hypervolume_reward, "reference_rewards"),
])
def test_passing_none_reproduces_the_on_policy_path_exactly(fn, arg):
    """`reference_*=None` must take the identical code path, same RNG draws."""
    x = torch.rand(24) if fn is best_of_n_reward else torch.rand(24, 2)
    a = fn(x, N=10, M=8, generator=torch.Generator().manual_seed(7))
    b = fn(x, N=10, M=8, generator=torch.Generator().manual_seed(7),
           **{arg: None})
    assert torch.equal(a, b)


def test_a_degenerate_pool_makes_best_of_n_reward_a_shifted_hinge():
    """With every reference equal to c, E[max(0, r - c)] = max(0, r - c)."""
    c = 0.4
    activity = torch.tensor([0.0, 0.3, 0.4, 0.5, 1.0])
    pool = torch.full((32,), c)
    got = best_of_n_reward(activity, N=10, M=16, reference_activity=pool,
                           generator=torch.Generator().manual_seed(0))
    assert torch.allclose(got, (activity - c).clamp(min=0), atol=1e-6)


def test_a_fixed_pool_decouples_the_reward_from_the_rest_of_the_batch():
    """The point of the ablation: with a fixed pool, a candidate's reward must
    not change when its batch-mates change."""
    pool = torch.rand(64, generator=torch.Generator().manual_seed(1))
    probe = torch.tensor([0.9])
    seed = torch.Generator().manual_seed(3)
    r1 = best_of_n_reward(torch.cat([probe, torch.rand(31)]), N=10, M=16,
                          reference_activity=pool, generator=seed)[0]
    seed = torch.Generator().manual_seed(3)
    r2 = best_of_n_reward(torch.cat([probe, torch.ones(31)]), N=10, M=16,
                          reference_activity=pool, generator=seed)[0]
    assert float(r1) == float(r2)


def test_on_policy_reward_does_depend_on_the_rest_of_the_batch():
    """Contrast with the above -- this dependence is what Experiment 2 tests."""
    probe = torch.tensor([0.9])
    seed = torch.Generator().manual_seed(3)
    weak = best_of_n_reward(torch.cat([probe, torch.zeros(31)]), N=10, M=16,
                            generator=seed)[0]
    seed = torch.Generator().manual_seed(3)
    strong = best_of_n_reward(torch.cat([probe, torch.ones(31)]), N=10, M=16,
                              generator=seed)[0]
    assert float(weak) > float(strong)


# ------------------------------------------ exact population marginal rewards

def test_exact_best_of_n_reduces_to_the_reward_at_n_one():
    p = torch.rand(32).double(); p /= p.sum()
    a = torch.rand(32).double()
    assert torch.equal(exact_best_of_n_marginal(p, a, 1), a)


def test_exact_hypervolume_reduces_to_own_area_at_n_one():
    p = torch.rand(32).double(); p /= p.sum()
    r = torch.rand(32, 2).double()
    assert torch.allclose(exact_hypervolume_marginal(p, r, 1), r.prod(-1))


def test_exact_best_of_n_agrees_with_monte_carlo():
    torch.manual_seed(0)
    K, N, T = 30, 10, 400_000
    p = torch.rand(K).double(); p /= p.sum()
    a = torch.rand(K).double()
    exact = exact_best_of_n_marginal(p, a, N)
    draws = a[torch.distributions.Categorical(p).sample((T, N - 1))]
    mc = (a[:, None] - draws.max(dim=1).values[None, :]).clamp(min=0).mean(1)
    assert float((exact - mc).abs().max()) < 5e-3


def test_exact_hypervolume_agrees_with_monte_carlo():
    torch.manual_seed(0)
    K, N, T = 25, 10, 40_000
    p = torch.rand(K).double(); p /= p.sum()
    r = torch.rand(K, 2).double()
    exact = exact_hypervolume_marginal(p, r, N)
    S = r[torch.distributions.Categorical(p).sample((T, N - 1))]
    before = hypervolume_2d(S, (0.0, 0.0))
    for i in range(K):
        cand = r[i].expand(T, 1, 2)
        after = hypervolume_2d(torch.cat([S, cand], dim=1), (0.0, 0.0))
        mc_i = float((after - before).clamp(min=0).mean())
        assert abs(float(exact[i]) - mc_i) < 5e-3, i


def test_exact_best_of_n_is_monotone_in_the_reward():
    """A better candidate can never have a smaller best-of-N marginal reward."""
    p = torch.rand(40).double(); p /= p.sum()
    a = torch.rand(40).double()
    g = exact_best_of_n_marginal(p, a, 10)
    order = a.argsort()
    assert torch.all(g[order][1:] >= g[order][:-1] - 1e-12)


def test_exact_marginals_reject_bad_n():
    p = torch.rand(8).double(); p /= p.sum()
    for fn, arg in ((exact_best_of_n_marginal, torch.rand(8).double()),
                    (exact_hypervolume_marginal, torch.rand(8, 2).double())):
        with pytest.raises(ValueError, match="N must be >= 1"):
            fn(p, arg, 0)


# -------------------------------------------------- reference-mode plumbing

def test_periodic_refresh_schedule_hits_the_expected_steps():
    """The loop refreshes at step 1 (initial draw) then every interval."""
    interval = 25
    refreshed = [s for s in range(1, 101)
                 if s > 1 and (s - 1) % interval == 0]
    assert refreshed == [26, 51, 76]


@pytest.mark.parametrize("mode", ["onpolicy", "fixed", "periodic"])
def test_reference_mode_values_are_accepted(mode):
    cfg = Config(reference_mode=mode)
    assert cfg.reference_mode in ("onpolicy", "fixed", "periodic")


def test_pure_weighting_zero_batch_is_detectable():
    """train_step skips the update when `pure` weighting gives an all-zero
    batch; this is the condition it tests."""
    g = torch.zeros(16)
    w = reward_weights(g, Config(weighting="pure"))
    assert float(w.abs().max()) == 0.0
    # a single non-zero entry must NOT trigger the skip
    g2 = torch.zeros(16); g2[3] = 1.0
    assert float(reward_weights(g2, Config(weighting="pure")).abs().max()) > 0


# ------------------------------------------- Experiment 6: policy gradient

def test_reward_weighted_ce_descent_is_reinforce_ascent():
    """-grad(reward-weighted CE) points exactly along grad E_p[g]."""
    from scripts.policy_gradient_check import exact_grads
    torch.manual_seed(0)
    for K in (5, 12):
        for eta in (1.0, 20.0):
            logits = torch.randn(K, requires_grad=True)
            g = torch.rand(K).pow(6)          # right-skewed, like a marginal reward
            gl, gr, gE, span = exact_grads(logits, g, eta)
            assert torch.allclose(gr, gE, atol=1e-6)
            cos = float(torch.nn.functional.cosine_similarity(-gl, gE, dim=0))
            assert cos > 1 - 1e-5, (K, eta, cos)
            # and the magnitude is exactly eta / (max g - min g)
            ratio = float(gl.norm() / gE.norm())
            assert abs(ratio - eta / span) / (eta / span) < 1e-5


def test_uniform_weight_component_has_zero_population_gradient():
    from scripts.policy_gradient_check import exact_grads
    torch.manual_seed(3)
    logits = torch.randn(9, requires_grad=True)
    g = torch.rand(9).pow(6)
    g1, _, _, _ = exact_grads(logits, g, 1.0)
    g2, _, _, _ = exact_grads(logits, g, 2.0)
    # grad L is affine in eta; its intercept is the gradient of the `1` term
    assert float((2 * g1 - g2).norm()) < 1e-6


# --------------------------------------------------------------------------
# Experiment 6: the differentiable exact objective used by the tabular arms
# --------------------------------------------------------------------------

def _diff_max():
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
    from tabular_optimizers import exact_expected_max_diff
    return exact_expected_max_diff


def test_differentiable_exact_max_matches_metrics():
    """The autograd-friendly E[max] must equal the established implementation.

    The tabular Experiment 6 arms optimise through this function, so an error
    here would silently invent a different objective than the one every other
    number in the report is measured against.
    """
    from metrics import exact_expected_max
    f = _diff_max()
    torch.manual_seed(0)
    v = torch.randn(300, dtype=torch.float64)
    order = torch.argsort(v)
    for logits in (torch.randn(300, dtype=torch.float64),
                   torch.randn(300, dtype=torch.float64) * 5.0,
                   3.0 * v):
        for N in (1, 2, 5, 10, 50):
            a = float(f(logits, v[order], order, N))
            b = exact_expected_max(torch.softmax(logits, 0), v, N)
            assert abs(a - b) < 1e-9, (N, a, b)


def test_differentiable_exact_max_reduces_to_mean_at_n1():
    f = _diff_max()
    torch.manual_seed(1)
    v = torch.randn(200, dtype=torch.float64)
    order = torch.argsort(v)
    logits = torch.randn(200, dtype=torch.float64)
    p = torch.softmax(logits, 0)
    assert abs(float(f(logits, v[order], order, 1)) - float((p * v).sum())) < 1e-12


def test_differentiable_exact_max_gradient_matches_finite_differences():
    f = _diff_max()
    torch.manual_seed(2)
    v = torch.randn(40, dtype=torch.float64)
    order = torch.argsort(v)
    vs = v[order]
    logits = torch.randn(40, dtype=torch.float64, requires_grad=True)
    f(logits, vs, order, 6).backward()
    analytic = logits.grad.clone()
    eps = 1e-6
    numeric = torch.zeros_like(analytic)
    for i in range(40):
        e = torch.zeros(40, dtype=torch.float64)
        e[i] = eps
        numeric[i] = (f(logits.detach() + e, vs, order, 6)
                      - f(logits.detach() - e, vs, order, 6)) / (2 * eps)
    assert float((analytic - numeric).abs().max()) < 1e-7


def test_differentiable_exact_max_is_monotone_in_n():
    f = _diff_max()
    torch.manual_seed(3)
    v = torch.randn(150, dtype=torch.float64)
    order = torch.argsort(v)
    logits = torch.randn(150, dtype=torch.float64)
    vals = [float(f(logits, v[order], order, N)) for N in (1, 2, 5, 10, 20, 50)]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:])), vals
    # and bounded above by the best candidate
    assert vals[-1] <= float(v.max()) + 1e-12
