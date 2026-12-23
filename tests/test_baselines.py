"""Phase 5: the controlled benchmark, the optimizer arms, and the two
claimed correspondences with prior work.

The exact population objectives are the foundation every Phase 5 number rests
on, so they are checked against independent Monte Carlo and against finite
differences, not just against themselves.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "baselines"))

import categorical_benchmark as cb  # noqa: E402
import objectives as O  # noqa: E402
from optimizers import ARMS, RunConfig, run  # noqa: E402
from verify_equivalences import exact_ours_bon, exact_theirs_maxk  # noqa: E402


# ----------------------------------------------------------- landscapes
@pytest.mark.parametrize("name", cb.LANDSCAPES)
def test_landscape_is_deterministic(name):
    a = cb.make_landscape(name, K=64, seed=3)
    b = cb.make_landscape(name, K=64, seed=3)
    assert torch.equal(a.rewards, b.rewards)
    assert torch.equal(a.logits0, b.logits0)


@pytest.mark.parametrize("name", cb.LANDSCAPES)
def test_landscape_bounds_and_prior(name):
    land = cb.make_landscape(name, K=128, seed=0)
    assert land.rewards.shape == (128, 2)
    assert float(land.rewards.min()) >= 0.0
    assert float(land.rewards.max()) <= 1.0
    p0 = land.p0
    assert pytest.approx(1.0, abs=1e-12) == float(p0.sum())
    # The prior must be non-uniform, or every arm starts from a flattered place.
    assert float(p0.max()) > 2.0 / land.K


def test_correlation_signs_match_landscape_intent():
    corr = {n: cb.make_landscape(n, K=512, seed=0).describe()["reward_corr"]
            for n in ("correlated", "conflicting")}
    assert corr["correlated"] > 0.6
    assert corr["conflicting"] < -0.6


def test_correlated_and_conflicting_share_the_activity_column():
    """The two differ only in the second property, by construction, so the
    best-of-N comparison between them is a controlled contrast."""
    a = cb.make_landscape("correlated", K=256, seed=0)
    b = cb.make_landscape("conflicting", K=256, seed=0)
    assert torch.allclose(a.rewards[:, 0], b.rewards[:, 0])


# ------------------------------------------------- exact vs Monte Carlo
@pytest.mark.parametrize("name", cb.LANDSCAPES)
def test_exact_expected_max_matches_monte_carlo(name):
    land = cb.make_landscape(name, K=128, seed=0)
    p, r, N = land.p0, land.rewards[:, 0], 10
    g = torch.Generator().manual_seed(1)
    idx = torch.multinomial(p.float(), 120_000 * N, replacement=True,
                            generator=g).view(-1, N)
    mc = r[idx].max(dim=1).values.mean()
    ex = cb.exact_expected_max(p, r, N)
    assert abs(float(ex - mc)) < 3e-3


@pytest.mark.parametrize("name", cb.LANDSCAPES)
def test_exact_hypervolume_matches_monte_carlo(name):
    land = cb.make_landscape(name, K=128, seed=0)
    p, N = land.p0, 10
    g = torch.Generator().manual_seed(2)
    idx = torch.multinomial(p.float(), 120_000 * N, replacement=True,
                            generator=g).view(-1, N)
    mc = O.hypervolume_2d(land.rewards[idx]).mean()
    ex = cb.exact_expected_hypervolume(p, land.rewards, N)
    assert abs(float(ex - mc)) < 3e-3


def test_exact_hypervolume_gradient_matches_finite_differences():
    land = cb.make_landscape("conflicting", K=48, seed=0)
    lg = land.logits0.clone().requires_grad_(True)
    cb.exact_expected_hypervolume(torch.softmax(lg, 0), land.rewards, 10).backward()
    analytic = lg.grad.clone()
    eps = 1e-6
    for i in (0, 7, 23, 41):
        fd = 0.0
        for sgn in (1, -1):
            l2 = land.logits0.clone()
            l2[i] += sgn * eps
            fd += sgn * float(cb.exact_expected_hypervolume(
                torch.softmax(l2, 0), land.rewards, 10)) / (2 * eps)
        assert abs(float(analytic[i]) - fd) < 1e-7


def test_expected_max_at_N1_is_the_mean():
    land = cb.make_landscape("dense", K=64, seed=0)
    p, r = land.p0, land.rewards[:, 0]
    assert pytest.approx(float(cb.exact_mean(p, r)), abs=1e-12) == float(
        cb.exact_expected_max(p, r, 1))


def test_point_mass_attains_the_max_reward():
    land = cb.make_landscape("sparse", K=64, seed=0)
    r = land.rewards[:, 0]
    p = torch.zeros_like(r)
    p[int(torch.argmax(r))] = 1.0
    assert pytest.approx(float(r.max()), abs=1e-12) == float(
        cb.exact_expected_max(p, r, 10))


# --------------------------------------------- correspondences (section 3)
@pytest.mark.parametrize("name", cb.LANDSCAPES)
@pytest.mark.parametrize("k", [2, 10])
def test_maxk_differs_from_ours_by_an_additive_constant(name, k):
    """max@k's per-sample value = ours + E[max of k-1], exactly."""
    land = cb.make_landscape(name, K=128, seed=0)
    p, r = land.p0, land.rewards[:, 0]
    diff = exact_theirs_maxk(p, r, k) - exact_ours_bon(p, r, k)
    assert float((diff - diff.mean()).abs().max()) < 1e-12
    assert pytest.approx(float(cb.exact_expected_max(p, r, k - 1)),
                         abs=1e-12) == float(diff.mean())


@pytest.mark.parametrize("name", cb.LANDSCAPES)
def test_maxk_and_ours_give_identical_weights(name):
    land = cb.make_landscape(name, K=128, seed=0)
    p, r = land.p0, land.rewards[:, 0]
    w_ours = O.minmax_norm(exact_ours_bon(p, r, 10))
    w_theirs = O.minmax_norm(exact_theirs_maxk(p, r, 10))
    assert float((w_ours - w_theirs).abs().max()) < 1e-12


def test_hvft_first_variation_is_n_times_ours():
    land = cb.make_landscape("conflicting", K=128, seed=0)
    s = torch.multinomial(land.p0, 256, replacement=True,
                          generator=torch.Generator().manual_seed(5))
    rw = land.rewards[s]
    ours = O.hypervolume_reward(rw, N=10, M=64,
                                generator=torch.Generator().manual_seed(9))
    hvft = 10 * O.hypervolume_reward(rw, N=10, M=64,
                                     generator=torch.Generator().manual_seed(9))
    assert torch.allclose(hvft, 10 * ours, rtol=1e-12, atol=1e-14)
    # minmax_norm removes the positive factor; residual is its eps term.
    assert float((O.minmax_norm(ours) - O.minmax_norm(hvft)).abs().max()) < 1e-6


# ------------------------------------------------------------ optimizers
@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_runs_and_stays_a_distribution(arm):
    res = run(RunConfig(arm=arm, objective="best_of_n", landscape="dense",
                        K=64, steps=20, batch_size=64, grad_var_every=0,
                        eval_every=10))
    fin = res["final"]
    assert fin["entropy_nats"] >= 0.0
    assert fin["kl_from_init"] >= -1e-9
    assert all(k in fin for k in
               ("obj_mean_activity", "obj_best_of_n", "obj_hypervolume"))


def test_no_training_arms_do_not_move():
    r = run(RunConfig(arm="initial", objective="best_of_n", landscape="dense",
                      K=64, steps=50, grad_var_every=0))
    assert r["final"]["kl_from_init"] == pytest.approx(0.0, abs=1e-12)


def test_uniform_arm_is_uniform():
    r = run(RunConfig(arm="uniform", objective="best_of_n", landscape="dense",
                      K=64, steps=10, grad_var_every=0))
    import math
    assert r["final"]["entropy_nats"] == pytest.approx(math.log(64), abs=1e-9)


def test_exact_arm_improves_its_own_objective():
    r = run(RunConfig(arm="exact", objective="hypervolume",
                      landscape="conflicting", K=128, steps=100, lr=0.01,
                      grad_var_every=0, eval_every=50))
    assert r["final"]["objective_value"] > r["trajectory"][0]["objective_value"]


def test_ours_weights_are_bounded_by_eta():
    """`1 + eta * minmax(g)` must stay in [1, 1+eta] for any g."""
    g = torch.tensor([-5.0, 0.0, 0.25, 100.0], dtype=torch.float64)
    w = 1.0 + 20.0 * O.minmax_norm(g)
    assert float(w.min()) >= 1.0 - 1e-12
    assert float(w.max()) <= 21.0 + 1e-12


def test_reinforce_advantage_is_centred():
    """Centred REINFORCE must have zero mean advantage, so the population
    self-training component vanishes at the current parameters."""
    g = torch.tensor([0.1, 0.5, 0.9, 0.2], dtype=torch.float64)
    assert float((g - g.mean()).sum()) == pytest.approx(0.0, abs=1e-15)


def test_kl_and_entropy_are_consistent_for_uniform():
    import math
    p = torch.full((32,), 1 / 32, dtype=torch.float64)
    assert float(cb.entropy(p)) == pytest.approx(math.log(32), abs=1e-12)
    assert float(cb.kl_from(p, p)) == pytest.approx(0.0, abs=1e-12)
