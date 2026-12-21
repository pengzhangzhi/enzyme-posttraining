"""Tests for the exact distribution-level metrics."""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import metrics as M  # noqa: E402


# --------------------------------------------------- exact best-of-N


def test_expected_max_n_one_is_the_mean():
    torch.manual_seed(0)
    p = torch.rand(50).double()
    p /= p.sum()
    r = torch.randn(50).double()
    assert math.isclose(
        M.exact_expected_max(p, r, 1), float((p * r).sum()), rel_tol=1e-12
    )


def test_expected_max_matches_monte_carlo_on_toy_distribution():
    """Exact E[max] against Monte Carlo on a small categorical."""
    torch.manual_seed(1)
    K = 12
    p = torch.rand(K).double()
    p /= p.sum()
    r = torch.randn(K).double()

    for N in (1, 2, 5, 10):
        exact = M.exact_expected_max(p, r, N)
        g = torch.Generator().manual_seed(100 + N)
        draws = torch.multinomial(
            p.expand(400_000, K), num_samples=N, replacement=True, generator=g
        )
        mc = float(r[draws].max(dim=-1).values.mean())
        assert abs(exact - mc) < 0.01, (N, exact, mc)


def test_expected_max_increases_with_n():
    torch.manual_seed(2)
    p = torch.rand(30).double()
    p /= p.sum()
    r = torch.randn(30).double()
    vals = [M.exact_expected_max(p, r, N) for N in (1, 2, 5, 10, 50, 100)]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))
    assert math.isclose(vals[-1], float(r.max()), abs_tol=0.05) or vals[-1] <= float(r.max())


def test_expected_max_handles_ties_and_zero_probability_entries():
    # Two entries share a reward; one entry has zero probability.
    p = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float64)
    r = torch.tensor([1.0, 1.0, 99.0], dtype=torch.float64)
    assert math.isclose(M.exact_expected_max(p, r, 7), 1.0, rel_tol=1e-12)


def test_expected_max_degenerate_point_mass():
    p = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64)
    r = torch.tensor([-5.0, 2.0, 9.0], dtype=torch.float64)
    assert math.isclose(M.exact_expected_max(p, r, 10), 2.0, rel_tol=1e-12)


def test_expected_max_rejects_bad_n():
    with pytest.raises(ValueError):
        M.exact_expected_max(torch.tensor([1.0]), torch.tensor([1.0]), 0)


# ------------------------------------------------- discovery probability


def test_discovery_probability():
    p = torch.tensor([0.7, 0.2, 0.1], dtype=torch.float64)
    r = torch.tensor([0.0, 1.0, 2.0], dtype=torch.float64)
    p1, pN = M.discovery_probability(p, r, threshold=1.0, N=10)
    assert math.isclose(p1, 0.3, rel_tol=1e-12)
    assert math.isclose(pN, 1 - 0.7**10, rel_tol=1e-12)


def test_joint_threshold_probability():
    p = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    a = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64)
    e = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)
    p1, pN = M.joint_threshold_probability(p, a, e, 0.5, 0.5, N=4)
    assert math.isclose(p1, 0.3, rel_tol=1e-12)
    assert math.isclose(pN, 1 - 0.7**4, rel_tol=1e-12)


# ------------------------------------------------------- hypervolume


def test_expected_hypervolume_mc_matches_exact():
    """The MC estimator and the exact finite-landscape computation agree."""
    torch.manual_seed(3)
    K = 40
    p = torch.rand(K).double()
    p /= p.sum()
    r = torch.rand(K, 2).double()

    for N in (1, 2, 5, 10):
        exact = M.exact_expected_hypervolume(p, r, N)
        mc = M.expected_hypervolume_mc(p, r, N, n_groups=200_000, seed=11)
        assert exact is not None
        assert abs(exact - mc) < 0.003, (N, exact, mc)


def test_exact_expected_hypervolume_n_one_is_mean_product():
    torch.manual_seed(4)
    K = 25
    p = torch.rand(K).double()
    p /= p.sum()
    r = torch.rand(K, 2).double()
    expected = float((p * r[:, 0] * r[:, 1]).sum())
    assert math.isclose(
        M.exact_expected_hypervolume(p, r, 1), expected, rel_tol=1e-10
    )


def test_exact_expected_hypervolume_point_mass():
    p = torch.tensor([0.0, 1.0], dtype=torch.float64)
    r = torch.tensor([[0.9, 0.9], [0.5, 0.8]], dtype=torch.float64)
    assert math.isclose(M.exact_expected_hypervolume(p, r, 5), 0.4, rel_tol=1e-10)


def test_expected_hypervolume_increases_with_n():
    torch.manual_seed(5)
    K = 30
    p = torch.rand(K).double()
    p /= p.sum()
    r = torch.rand(K, 2).double()
    vals = [M.exact_expected_hypervolume(p, r, N) for N in (1, 2, 5, 10, 20)]
    assert all(b >= a - 1e-12 for a, b in zip(vals, vals[1:]))


def test_exact_hypervolume_returns_none_when_grid_too_large():
    p = torch.full((2000,), 1 / 2000).double()
    r = torch.rand(2000, 2).double()
    assert M.exact_expected_hypervolume(p, r, 5, max_cells=1000) is None


def test_expected_hypervolume_common_random_numbers_are_reproducible():
    torch.manual_seed(6)
    p = torch.rand(20).double()
    p /= p.sum()
    r = torch.rand(20, 2).double()
    a = M.expected_hypervolume_mc(p, r, 10, n_groups=5000, seed=42)
    b = M.expected_hypervolume_mc(p, r, 10, n_groups=5000, seed=42)
    assert a == b


# ---------------------------------------------------------- diversity


def test_entropy_of_uniform_conditional():
    L, A = 7, 20
    p = torch.zeros(L, A).double()
    p[:, :19] = 1 / 19          # 19 allowed amino acids, wild type excluded
    m = M.entropy_metrics(p)
    assert math.isclose(m["mean_conditional_entropy_nats"], math.log(19), rel_tol=1e-12)
    assert math.isclose(m["joint_entropy_nats"], math.log(19 * L), rel_tol=1e-12)
    assert math.isclose(m["effective_support_size"], 19 * L, rel_tol=1e-9)
    assert math.isclose(m["effective_aa_per_position"], 19, rel_tol=1e-9)


def test_entropy_of_deterministic_conditional_is_zero():
    p = torch.zeros(4, 20).double()
    p[:, 3] = 1.0
    m = M.entropy_metrics(p)
    assert math.isclose(m["mean_conditional_entropy_nats"], 0.0, abs_tol=1e-12)
    assert math.isclose(m["joint_entropy_nats"], math.log(4), rel_tol=1e-12)


def test_position_entropy_shape_and_values():
    p = torch.zeros(3, 20).double()
    p[0, :2] = 0.5
    p[1, 0] = 1.0
    p[2, :4] = 0.25
    h = M.position_entropy(p)
    assert h.shape == (3,)
    assert math.isclose(float(h[0]), math.log(2), rel_tol=1e-12)
    assert math.isclose(float(h[1]), 0.0, abs_tol=1e-12)
    assert math.isclose(float(h[2]), math.log(4), rel_tol=1e-12)


def test_expected_unique_mutations():
    p = torch.tensor([0.5, 0.5], dtype=torch.float64)
    # E[unique in 2 draws] = 2 * (1 - 0.5^2) = 1.5
    assert math.isclose(M.expected_unique_mutations(p, 2), 1.5, rel_tol=1e-12)
    assert math.isclose(M.expected_unique_mutations(p, 1), 1.0, rel_tol=1e-12)


def test_amino_acid_frequencies_sum_to_one():
    torch.manual_seed(7)
    p = torch.rand(10, 20).double()
    p /= p.sum()
    f = M.amino_acid_frequencies(p)
    assert f.shape == (20,)
    assert math.isclose(float(f.sum()), 1.0, rel_tol=1e-12)


def test_flatten():
    x = torch.zeros(5, 20, 2)
    assert M.flatten(x).shape == (100, 2)
    assert M.flatten(torch.zeros(5, 20)).shape == (100,)


def test_exact_hypervolume_multi_matches_single_n():
    """Building the survival grid once must give identical results."""
    torch.manual_seed(8)
    K = 40
    p = torch.rand(K, dtype=torch.float64)
    p /= p.sum()
    r = torch.rand(K, 2, dtype=torch.float64)
    n_values = [1, 2, 5, 10, 20, 50, 100]
    multi = M.exact_expected_hypervolume_multi(p, r, n_values)
    assert set(multi) == set(n_values)
    for N in n_values:
        single = M.exact_expected_hypervolume(p, r, N)
        assert math.isclose(multi[N], single, rel_tol=1e-12), (N, multi[N], single)


def test_exact_hypervolume_multi_respects_the_cell_budget():
    p = torch.full((2000,), 1 / 2000, dtype=torch.float64)
    r = torch.rand(2000, 2, dtype=torch.float64)
    assert M.exact_expected_hypervolume_multi(p, r, [5], max_cells=1000) is None
