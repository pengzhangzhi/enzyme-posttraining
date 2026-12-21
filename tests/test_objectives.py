"""Tests for the marginal-reward objectives and the 2-D hypervolume.

Synthetic cases here validate the *implementation* only; they are not
scientific claims about the enzyme problem.
"""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from objectives import (  # noqa: E402
    best_of_n_reward,
    hypervolume_2d,
    hypervolume_reward,
    marginal_reward,
    mean_reward,
    minmax_norm,
    sample_reference_indices,
    scalarized_reward,
)


# ------------------------------------------------------------- weights


def test_minmax_norm_range():
    g = torch.randn(256).double()
    n = minmax_norm(g)
    assert n.min() >= 0 and n.max() <= 1
    assert torch.isfinite(n).all()


def test_constant_marginal_reward_gives_unit_weights():
    """Constant g -> minmax_norm 0 -> weights exactly 1."""
    for eta in (0.0, 0.1, 1.0, 3.0):
        g = torch.full((64,), 0.7, dtype=torch.float64)
        w = 1.0 + eta * minmax_norm(g)
        assert torch.allclose(w, torch.ones_like(w)), eta


def test_weights_bounded_by_one_plus_eta():
    eta = 1.0
    g = torch.randn(512).double() * 10
    w = 1.0 + eta * minmax_norm(g)
    assert torch.isfinite(w).all()
    assert (w > 0).all()
    assert w.min() >= 1.0 - 1e-12
    assert w.max() <= 1.0 + eta + 1e-12


# --------------------------------------------------- reference sampling


def test_reference_indices_exclude_self():
    idx = sample_reference_indices(16, 32, 9, exclude_self=True)
    assert idx.shape == (16, 32, 9)
    for i in range(16):
        assert (idx[i] != i).all(), f"sample {i} referenced itself"
    assert idx.min() >= 0 and idx.max() <= 15


def test_reference_indices_cover_all_others_uniformly():
    """With replacement and uniform over the other B-1 indices."""
    B = 8
    idx = sample_reference_indices(B, 20000, 1, exclude_self=True)
    counts = torch.bincount(idx[0].flatten(), minlength=B).double()
    assert counts[0] == 0
    freq = counts[1:] / counts.sum()
    assert torch.allclose(freq, torch.full_like(freq, 1 / (B - 1)), atol=0.02)


def test_reference_indices_requires_two_samples():
    with pytest.raises(ValueError, match="batch_size >= 2"):
        sample_reference_indices(1, 4, 2, exclude_self=True)


def test_reference_group_size_zero():
    idx = sample_reference_indices(4, 3, 0)
    assert idx.shape == (4, 3, 0)


# ----------------------------------------------------------- best-of-N


def test_best_of_n_with_n_one_is_mean_reward():
    a = torch.randn(64).double()
    assert torch.equal(best_of_n_reward(a, N=1), mean_reward(a))


def test_best_of_n_constant_rewards_give_zero_improvement():
    a = torch.full((64,), 1.234, dtype=torch.float64)
    g = best_of_n_reward(a, N=10, M=32)
    assert torch.allclose(g, torch.zeros_like(g))


def test_best_of_n_is_monotone_in_reward():
    """Against identical reference groups, a higher reward cannot have a
    smaller marginal improvement."""
    torch.manual_seed(0)
    a = torch.rand(64, dtype=torch.float64)
    # one shared set of M reference maxima, reused for every candidate
    ref_max = torch.rand(32, dtype=torch.float64)
    g = (a[:, None] - ref_max[None, :]).clamp(min=0).mean(dim=-1)
    order = torch.argsort(a)
    assert torch.all(torch.diff(g[order]) >= -1e-12)


def test_best_of_n_matches_brute_force():
    torch.manual_seed(1)
    a = torch.rand(32).double()
    g = torch.Generator().manual_seed(7)
    idx = sample_reference_indices(32, 64, 9, exclude_self=True, generator=g)
    expected = (a[:, None] - a[idx].max(dim=-1).values).clamp(min=0).mean(-1)
    g2 = torch.Generator().manual_seed(7)
    got = best_of_n_reward(a, N=10, M=64, generator=g2)
    assert torch.allclose(got, expected)


def test_best_of_n_rejects_bad_n():
    with pytest.raises(ValueError):
        best_of_n_reward(torch.rand(8), N=0)


# -------------------------------------------------------- scalarization


def test_scalarized_reward_endpoints():
    a = torch.rand(16).double()
    e = torch.rand(16).double()
    assert torch.allclose(scalarized_reward(a, e, alpha=1.0), a)
    assert torch.allclose(scalarized_reward(a, e, alpha=0.0), e)
    assert torch.allclose(scalarized_reward(a, e, alpha=0.5), 0.5 * (a + e))


# --------------------------------------------------------- hypervolume


def test_hypervolume_single_point_is_the_product():
    p = torch.tensor([[[0.5, 0.8]]], dtype=torch.float64)
    assert math.isclose(float(hypervolume_2d(p)), 0.4, rel_tol=1e-12)


def test_hypervolume_empty_set_is_zero():
    p = torch.zeros((3, 0, 2)).double()
    hv = hypervolume_2d(p)
    assert hv.shape == (3,)
    assert torch.all(hv == 0)


def test_hypervolume_duplicates_do_not_increase():
    one = torch.tensor([[0.5, 0.8]], dtype=torch.float64)
    two = torch.tensor([[0.5, 0.8], [0.5, 0.8]], dtype=torch.float64)
    assert torch.allclose(hypervolume_2d(one), hypervolume_2d(two))


def test_hypervolume_dominated_point_adds_nothing():
    dominating = torch.tensor([[0.9, 0.9]], dtype=torch.float64)
    with_dominated = torch.tensor([[0.9, 0.9], [0.4, 0.3]], dtype=torch.float64)
    assert torch.allclose(hypervolume_2d(dominating), hypervolume_2d(with_dominated))


def test_hypervolume_hand_computed_two_points():
    # (0.2, 0.9) and (0.8, 0.3): union = 0.2*0.9 + (0.8-0.2)*0.3 = 0.18 + 0.18
    p = torch.tensor([[0.2, 0.9], [0.8, 0.3]], dtype=torch.float64)
    assert math.isclose(float(hypervolume_2d(p)), 0.36, rel_tol=1e-12)


def test_hypervolume_hand_computed_three_points():
    # (0.1,1.0), (0.5,0.6), (1.0,0.2)
    # strips: 0.1*1.0 + 0.4*0.6 + 0.5*0.2 = 0.10 + 0.24 + 0.10 = 0.44
    p = torch.tensor([[0.1, 1.0], [0.5, 0.6], [1.0, 0.2]], dtype=torch.float64)
    assert math.isclose(float(hypervolume_2d(p)), 0.44, rel_tol=1e-12)


def test_hypervolume_points_at_or_below_reference_contribute_zero():
    p = torch.tensor([[0.0, 0.9], [0.7, 0.0], [-0.3, 0.5]], dtype=torch.float64)
    assert float(hypervolume_2d(p)) == 0.0


def test_hypervolume_nonzero_reference_point():
    p = torch.tensor([[0.5, 0.8]], dtype=torch.float64)
    hv = hypervolume_2d(p, reference_point=(0.1, 0.2))
    assert math.isclose(float(hv), 0.4 * 0.6, rel_tol=1e-12)


def test_hypervolume_batched_matches_loop():
    torch.manual_seed(2)
    p = torch.rand(5, 7, 4, 2).double()
    batched = hypervolume_2d(p)
    for i in range(5):
        for j in range(7):
            assert math.isclose(
                float(batched[i, j]), float(hypervolume_2d(p[i, j])), rel_tol=1e-12
            )


def test_hypervolume_matches_pymoo():
    pymoo = pytest.importorskip("pymoo")
    from pymoo.indicators.hv import HV

    torch.manual_seed(3)
    for _ in range(20):
        pts = torch.rand(6, 2).double()
        # pymoo minimises w.r.t. a reference point, so negate.
        ind = HV(ref_point=[0.0, 0.0])
        expected = ind(-pts.numpy())
        assert math.isclose(float(hypervolume_2d(pts)), float(expected), rel_tol=1e-9)


def test_hypervolume_reward_n_one_is_individual_hypervolume():
    r = torch.rand(16, 2).double()
    g = hypervolume_reward(r, N=1)
    assert torch.allclose(g, r[:, 0] * r[:, 1])


def test_hypervolume_reward_identical_vectors_give_zero():
    r = torch.full((32, 2), 0.6, dtype=torch.float64)
    g = hypervolume_reward(r, N=10, M=16)
    assert torch.allclose(g, torch.zeros_like(g))


def test_hypervolume_reward_is_nonnegative_and_finite():
    torch.manual_seed(4)
    r = torch.rand(64, 2).double()
    g = hypervolume_reward(r, N=10, M=32)
    assert g.shape == (64,)
    assert torch.isfinite(g).all() and (g >= 0).all()


def test_hypervolume_reward_dominated_candidate_gets_less():
    """A point dominated by every reference contributes zero."""
    r = torch.cat([torch.full((16, 2), 0.9, dtype=torch.float64),
                   torch.full((1, 2), 0.1, dtype=torch.float64)])
    g = hypervolume_reward(r, N=5, M=32)
    assert math.isclose(float(g[-1]), 0.0, abs_tol=1e-12)


# --------------------------------------------------------- dispatch


def test_marginal_reward_dispatch():
    torch.manual_seed(5)
    r = torch.rand(32, 2).double()
    for obj in ("mean_activity", "mean_expression", "best_of_n", "scalarized", "hypervolume"):
        g = marginal_reward(r, objective=obj, N=10, M=8)
        assert g.shape == (32,)
        assert torch.isfinite(g).all()
    with pytest.raises(ValueError, match="unknown objective"):
        marginal_reward(r, objective="nope")


def test_mean_activity_weights_invariant_to_affine_reward_scaling():
    """minmax_norm makes raw vs normalised activity equivalent for mean reward."""
    torch.manual_seed(6)
    r = torch.rand(64, 2).double()
    r2 = r.clone()
    r2[:, 0] = r[:, 0] * 7.5 - 3.0
    g1 = minmax_norm(marginal_reward(r, "mean_activity"))
    g2 = minmax_norm(marginal_reward(r2, "mean_activity"))
    assert torch.allclose(g1, g2)
