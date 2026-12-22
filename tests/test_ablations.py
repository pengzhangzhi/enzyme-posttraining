"""Tests for the Phase-3 ablation knobs.

The central requirement is that every default reproduces the original
algorithm bit-for-bit -- the ablations must not perturb the method they are
measured against.
"""
import pytest
import torch

from objectives import (best_of_n_reward, hypervolume_reward, marginal_reward,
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
