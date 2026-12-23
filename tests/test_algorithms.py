"""Unit tests for the Phase 6 comparison algorithms.

A tiny stand-in generator replaces ESM2: a free [L, 20] logit table whose
`ce_loss` has exactly the same contract as `ESM2MutationGenerator.ce_loss`
(per-sample masked cross entropy over the 20 amino-acid slots, no reduction).
That makes every algorithm's gradient checkable in closed form, which an
ESM2 forward would not.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms import ALGORITHMS, run_update  # noqa: E402

L, B = 7, 32


class MockGenerator:
    """A free logit table with the ce_loss contract of the real generator."""

    def __init__(self, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        self.logits = torch.randn(L, 20, generator=g, dtype=torch.float64,
                                  requires_grad=True)
        self.model = _Holder(self.logits)

    def ce_loss(self, positions, amino_acids):
        return F.cross_entropy(self.logits[positions], amino_acids,
                               reduction="none")

    def logp(self, positions, amino_acids):
        return -self.ce_loss(positions, amino_acids)


@dataclass
class _Holder:
    p: torch.Tensor

    def parameters(self):
        return [self.p]


@dataclass
class Cfg:
    micro_batch_size: int = B
    grad_clip: float | None = None
    top_q: float = 0.25
    adv_norm: str = "center"
    eta: float = 20.0
    clip: float = 0.2
    n_inner: int = 2
    kl_coef: float = 0.0
    dpo_beta: float = 0.1


def rollout(seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    pos = torch.randint(L, (B,), generator=g)
    aa = torch.randint(20, (B,), generator=g)
    rew = torch.rand(B, generator=g, dtype=torch.float64)
    return pos, aa, rew


def grad_of(gen, optimizer_cls=torch.optim.SGD):
    """Run one update with a zero-learning-rate optimizer and return the grad."""
    return optimizer_cls([gen.logits], lr=0.0)


def test_algorithm_registry():
    assert ALGORITHMS == ("affine_rwr", "rejection", "reinforce", "grpo", "dpo")


# ----------------------------------------------------------------- rejection


def test_rejection_keeps_exactly_top_q_and_matches_plain_ce():
    gen = MockGenerator()
    opt = grad_of(gen)
    pos, aa, rew = rollout()
    cfg = Cfg(top_q=0.25)
    res = run_update("rejection", gen, opt, cfg, pos, aa, rew)
    k = round(0.25 * B)
    assert res.extra["n_kept"] == k
    assert res.sampled_backwards == k
    got = gen.logits.grad.clone()

    keep = torch.topk(rew, k).indices
    gen2 = MockGenerator()
    ce = gen2.ce_loss(pos[keep], aa[keep]).mean()
    ce.backward()
    assert torch.allclose(got, gen2.logits.grad, atol=1e-12)


def test_rejection_is_invariant_to_monotone_reward_transforms():
    """It uses only the rank of g, so exp(g) must give the same gradient."""
    pos, aa, rew = rollout()
    grads = []
    for r in (rew, torch.exp(3 * rew)):
        gen = MockGenerator()
        run_update("rejection", gen, grad_of(gen), Cfg(), pos, aa, r)
        grads.append(gen.logits.grad.clone())
    assert torch.allclose(grads[0], grads[1], atol=1e-12)


# ----------------------------------------------------------------- reinforce


def test_reinforce_gradient_equals_minus_advantage_times_grad_logp():
    gen = MockGenerator()
    pos, aa, rew = rollout()
    run_update("reinforce", gen, grad_of(gen), Cfg(), pos, aa, rew)
    got = gen.logits.grad.clone()

    gen2 = MockGenerator()
    adv = (rew - rew.mean()).detach()
    loss = -(adv * gen2.logp(pos, aa)).mean()
    loss.backward()
    assert torch.allclose(got, gen2.logits.grad, atol=1e-12)


def test_reinforce_baseline_makes_a_constant_reward_a_zero_update():
    gen = MockGenerator()
    pos, aa, _ = rollout()
    res = run_update("reinforce", gen, grad_of(gen), Cfg(), pos, aa,
                     torch.full((B,), 0.7, dtype=torch.float64))
    assert res.grad_norm == pytest.approx(0.0, abs=1e-12)


def test_reinforce_std_norm_scales_the_advantage():
    pos, aa, rew = rollout()
    g1, g2 = MockGenerator(), MockGenerator()
    run_update("reinforce", g1, grad_of(g1), Cfg(adv_norm="center"), pos, aa, rew)
    run_update("reinforce", g2, grad_of(g2), Cfg(adv_norm="std"), pos, aa, rew)
    ratio = g2.logits.grad[g1.logits.grad.abs() > 1e-9] \
        / g1.logits.grad[g1.logits.grad.abs() > 1e-9]
    assert torch.allclose(ratio, ratio[0].expand_as(ratio), atol=1e-9)
    assert ratio[0].item() == pytest.approx(1.0 / rew.std().item(), rel=1e-9)


def test_reinforce_rejects_unknown_adv_norm():
    gen = MockGenerator()
    pos, aa, rew = rollout()
    with pytest.raises(ValueError, match="adv_norm"):
        run_update("reinforce", gen, grad_of(gen), Cfg(adv_norm="nope"),
                   pos, aa, rew)


# ---------------------------------------------------------------------- grpo


def test_grpo_with_one_inner_step_is_exactly_std_normalised_reinforce():
    """The Phase 5 degeneracy, stated as a test.

    With a single gradient step per fresh rollout the policy that produced
    `logp_old` IS the policy being differentiated, so the ratio is exactly 1,
    the clip cannot bind, and the update reduces to REINFORCE with a
    std-normalised advantage.  This is why Phase 6 runs n_inner >= 2.
    """
    pos, aa, rew = rollout()
    g1, g2 = MockGenerator(), MockGenerator()
    res = run_update("grpo", g1, grad_of(g1), Cfg(n_inner=1), pos, aa, rew)
    run_update("reinforce", g2, grad_of(g2), Cfg(adv_norm="std"), pos, aa, rew)
    assert res.extra["clip_frac"] == 0.0
    assert res.extra["mean_abs_ratio_dev"] == pytest.approx(0.0, abs=1e-12)
    assert torch.allclose(g1.logits.grad, g2.logits.grad, atol=1e-12)


def test_grpo_ratio_moves_away_from_one_once_the_policy_updates():
    gen = MockGenerator()
    opt = torch.optim.SGD([gen.logits], lr=0.5)   # a real step between inners
    pos, aa, rew = rollout()
    res = run_update("grpo", gen, opt, Cfg(n_inner=3), pos, aa, rew)
    assert res.extra["mean_abs_ratio_dev"] > 0.0
    assert res.extra["n_inner"] == 3
    assert res.sampled_backwards == 3 * B


def test_grpo_kl_penalty_is_non_negative_and_zero_on_policy():
    """k3 is exp(-x) + x - 1 >= 0, and exactly 0 when the ratio is 1."""
    for x in (-1.0, -0.1, 0.0, 0.1, 1.0):
        k3 = math.exp(-x) + x - 1.0
        assert k3 >= -1e-15
    assert math.exp(-0.0) + 0.0 - 1.0 == 0.0


# ----------------------------------------------------------------------- dpo


def test_dpo_requires_a_reference():
    gen = MockGenerator()
    pos, aa, rew = rollout()
    with pytest.raises(ValueError, match="reference"):
        run_update("dpo", gen, grad_of(gen), Cfg(), pos, aa, rew,
                   rng=torch.Generator().manual_seed(0))


def test_dpo_loss_is_log_two_when_policy_equals_reference():
    """At initialisation pi == pi_ref, so every implicit margin is 0."""
    gen, ref = MockGenerator(), MockGenerator()      # same seed -> same logits
    pos, aa, rew = rollout()
    res = run_update("dpo", gen, grad_of(gen), Cfg(), pos, aa, rew,
                     rng=torch.Generator().manual_seed(0), reference=ref)
    assert res.loss == pytest.approx(math.log(2.0), abs=1e-9)
    assert res.extra["implicit_margin"] == pytest.approx(0.0, abs=1e-9)


def test_dpo_drops_ties_and_counts_them():
    gen, ref = MockGenerator(), MockGenerator()
    pos, aa, _ = rollout()
    rew = torch.zeros(B, dtype=torch.float64)        # every pair is a tie
    res = run_update("dpo", gen, grad_of(gen), Cfg(), pos, aa, rew,
                     rng=torch.Generator().manual_seed(0), reference=ref)
    assert res.extra["n_pairs"] == 0
    assert res.extra["tie_frac"] == 1.0
    assert res.extra["skipped"] == 1
    assert res.grad_norm == 0.0


def test_dpo_pair_count_and_budget():
    gen, ref = MockGenerator(), MockGenerator()
    pos, aa, rew = rollout()
    res = run_update("dpo", gen, grad_of(gen), Cfg(), pos, aa, rew,
                     rng=torch.Generator().manual_seed(0), reference=ref)
    assert res.extra["n_pairs"] == B // 2            # continuous rewards, no ties
    assert res.sampled_backwards == B
    assert res.reference_forwards == B               # the extra cost of DPO


def test_dpo_gradient_matches_the_closed_form():
    gen, ref = MockGenerator(), MockGenerator(seed=5)
    pos, aa, rew = rollout()
    rng = torch.Generator().manual_seed(3)
    run_update("dpo", gen, grad_of(gen), Cfg(dpo_beta=0.4), pos, aa, rew,
               rng=rng, reference=ref)
    got = gen.logits.grad.clone()

    # Rebuild the same pairing and score it directly.
    gen2, ref2 = MockGenerator(), MockGenerator(seed=5)
    perm = torch.randperm(B, generator=torch.Generator().manual_seed(3))
    a_idx, b_idx = perm[0:B:2], perm[1:B:2]
    ga, gb = rew[a_idx], rew[b_idx]
    win = torch.where(ga >= gb, a_idx, b_idx)
    lose = torch.where(ga >= gb, b_idx, a_idx)
    dw = gen2.logp(pos[win], aa[win]) - ref2.logp(pos[win], aa[win]).detach()
    dl = gen2.logp(pos[lose], aa[lose]) - ref2.logp(pos[lose], aa[lose]).detach()
    (-F.logsigmoid(0.4 * (dw - dl))).mean().backward()
    assert torch.allclose(got, gen2.logits.grad, atol=1e-10)


def test_dpo_only_sees_the_sign_of_the_reward_gap():
    """Any monotone transform of g must leave the update unchanged."""
    pos, aa, rew = rollout()
    grads = []
    for r in (rew, rew ** 3 + 2.0):
        gen, ref = MockGenerator(), MockGenerator(seed=5)
        run_update("dpo", gen, grad_of(gen), Cfg(), pos, aa, r,
                   rng=torch.Generator().manual_seed(3), reference=ref)
        grads.append(gen.logits.grad.clone())
    assert torch.allclose(grads[0], grads[1], atol=1e-12)


# -------------------------------------------------------------------- budget


@pytest.mark.parametrize("alg,expect_backwards", [
    ("rejection", round(0.25 * B)), ("reinforce", B), ("grpo", 2 * B), ("dpo", B)])
def test_reward_budget_is_identical_and_gradient_budget_is_not(alg, expect_backwards):
    """Every arm sees the same B reward evaluations; the gradient cost differs.

    That asymmetry is the thing the compute-cost table has to report, so it
    is pinned here rather than assumed.
    """
    gen, ref = MockGenerator(), MockGenerator()
    pos, aa, rew = rollout()
    res = run_update(alg, gen, grad_of(gen), Cfg(), pos, aa, rew,
                     rng=torch.Generator().manual_seed(0), reference=ref)
    assert res.sampled_backwards == expect_backwards


def test_unknown_algorithm_raises():
    gen = MockGenerator()
    pos, aa, rew = rollout()
    with pytest.raises(ValueError, match="unknown algorithm"):
        run_update("nope", gen, grad_of(gen), Cfg(), pos, aa, rew)


def test_micro_batching_does_not_change_the_gradient():
    pos, aa, rew = rollout()
    grads = {}
    for micro in (B, B // 2, B // 4):
        gen, ref = MockGenerator(), MockGenerator(seed=5)
        run_update("dpo", gen, grad_of(gen), Cfg(micro_batch_size=micro),
                   pos, aa, rew, rng=torch.Generator().manual_seed(3),
                   reference=ref)
        grads[micro] = gen.logits.grad.clone()
    for micro in (B // 2, B // 4):
        assert torch.allclose(grads[B], grads[micro], atol=1e-12)
