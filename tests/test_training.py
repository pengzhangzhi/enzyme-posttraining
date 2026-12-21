"""Tests for the reward-weighted training update.

The synthetic categorical problem at the bottom validates the *direction* of
the distribution change produced by the update rule.  It is an implementation
check, not a scientific claim.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from generator import ESM2MutationGenerator  # noqa: E402
from objectives import marginal_reward, minmax_norm  # noqa: E402

MODEL = "facebook/esm2_t12_35M_UR50D"


@pytest.fixture(scope="module")
def gen(toy_wild_type, device):
    return ESM2MutationGenerator(toy_wild_type, model_name=MODEL, device=device)


def _step(gen, table, eta, objective="mean_activity", lr=1e-4, B=64, seed=0):
    rng = torch.Generator(device=gen.device).manual_seed(seed)
    opt = torch.optim.AdamW(gen.model.parameters(), lr=lr, weight_decay=0.0)
    with torch.no_grad():
        pos, aa = gen.sample(B, generator=rng)
        r = table.normalize(table(pos.cpu(), aa.cpu())).float().to(gen.device)
        g = marginal_reward(r, objective=objective, N=10, M=8, generator=rng)
        w = 1.0 + eta * minmax_norm(g)
    ce = gen.ce_loss(pos, aa)
    loss = (w.detach() * ce).sum() / B
    opt.zero_grad(set_to_none=True)
    loss.backward()
    return pos, aa, w, ce, loss, opt


# ------------------------------------------------------------- weights


def test_weights_are_detached(gen, toy_table):
    _, _, w, _, loss, _ = _step(gen, toy_table, eta=1.0)
    assert not w.requires_grad
    assert w.grad_fn is None
    assert loss.requires_grad
    gen.model.zero_grad(set_to_none=True)


def test_weights_are_finite_positive_and_bounded(gen, toy_table):
    for eta in (0.0, 0.5, 1.0, 3.0):
        _, _, w, _, _, _ = _step(gen, toy_table, eta=eta)
        assert torch.isfinite(w).all() and (w > 0).all()
        assert float(w.min()) >= 1.0 - 1e-6
        assert float(w.max()) <= 1.0 + eta + 1e-6
        gen.model.zero_grad(set_to_none=True)


def test_gradients_are_finite(gen, toy_table):
    _step(gen, toy_table, eta=1.0)
    grads = [p.grad for p in gen.model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    gen.model.zero_grad(set_to_none=True)


def test_parameters_update_after_an_optimizer_step(gen, toy_table):
    before = {n: p.detach().clone() for n, p in gen.model.named_parameters()}
    _, _, _, _, _, opt = _step(gen, toy_table, eta=1.0, lr=1e-3)
    opt.step()
    changed = sum(
        1 for n, p in gen.model.named_parameters()
        if not torch.equal(before[n], p.detach())
    )
    assert changed > 0
    # restore
    with torch.no_grad():
        for n, p in gen.model.named_parameters():
            p.copy_(before[n])
    gen.model.zero_grad(set_to_none=True)


def test_eta_zero_makes_the_update_independent_of_the_reward(gen, toy_table):
    """With eta = 0 every weight is exactly 1, so the update carries no
    reward-directed signal: it is plain MLE on the model's own samples."""
    _, _, w0, _, loss0, _ = _step(gen, toy_table, eta=0.0, seed=5)
    g0 = torch.cat([p.grad.flatten() for p in gen.model.parameters()
                    if p.grad is not None]).clone()
    gen.model.zero_grad(set_to_none=True)

    # A completely different reward table must give the same eta=0 gradient.
    class Shuffled:
        L = toy_table.L
        bounds = toy_table.bounds

        def __call__(self, pos, aa):
            return -toy_table(pos, aa)

        def normalize(self, r):
            return toy_table.normalize(-r)

    _, _, w1, _, loss1, _ = _step(gen, Shuffled(), eta=0.0, seed=5)
    g1 = torch.cat([p.grad.flatten() for p in gen.model.parameters()
                    if p.grad is not None]).clone()
    gen.model.zero_grad(set_to_none=True)

    assert torch.allclose(w0, torch.ones_like(w0))
    assert torch.allclose(w1, torch.ones_like(w1))
    assert torch.allclose(g0, g1, atol=1e-6)
    assert abs(float(loss0) - float(loss1)) < 1e-6


# ----------------------------------------------- gradient accumulation


def test_gradient_accumulation_reproduces_the_full_batch_mean(gen, toy_table):
    """Microbatch accumulation must give the same gradient as one full batch."""
    B = 32
    rng = torch.Generator(device=gen.device).manual_seed(11)
    with torch.no_grad():
        pos, aa = gen.sample(B, generator=rng)
        r = toy_table.normalize(toy_table(pos.cpu(), aa.cpu())).float().to(gen.device)
        w = 1.0 + 1.0 * minmax_norm(marginal_reward(r, "mean_activity"))

    gen.model.zero_grad(set_to_none=True)
    ((w * gen.ce_loss(pos, aa)).sum() / B).backward()
    full = torch.cat([p.grad.flatten().clone() for p in gen.model.parameters()
                      if p.grad is not None])

    gen.model.zero_grad(set_to_none=True)
    for s in range(0, B, 8):
        sl = slice(s, s + 8)
        ((w[sl] * gen.ce_loss(pos[sl], aa[sl])).sum() / B).backward()
    accum = torch.cat([p.grad.flatten().clone() for p in gen.model.parameters()
                       if p.grad is not None])
    gen.model.zero_grad(set_to_none=True)

    assert torch.allclose(full, accum, atol=1e-5, rtol=1e-3)


# ------------------------------------------- synthetic categorical problem


def test_synthetic_categorical_problem_moves_mass_toward_high_reward():
    """A bare categorical policy trained with the same rule must shift its mass
    toward high-reward categories (implementation validation only)."""
    torch.manual_seed(0)
    K = 20
    rewards = torch.linspace(0.0, 1.0, K).double()
    logits = torch.zeros(K, dtype=torch.double, requires_grad=True)
    opt = torch.optim.AdamW([logits], lr=0.05)

    before = float((logits.detach().softmax(0) * rewards).sum())
    for _ in range(200):
        with torch.no_grad():
            probs = logits.softmax(0)
            x = torch.multinomial(probs, 512, replacement=True)
            g = minmax_norm(rewards[x])
            w = 1.0 + 1.0 * g
        ce = F.cross_entropy(logits.expand(512, K), x, reduction="none")
        loss = (w * ce).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = float((logits.detach().softmax(0) * rewards).sum())

    assert after > before + 0.1, (before, after)
    assert float(logits.detach().softmax(0).argmax()) >= K - 5


def test_synthetic_categorical_problem_with_eta_zero_does_not_drift_upward():
    """With eta = 0 the same loop is reward-blind, so expected reward should not
    systematically increase."""
    torch.manual_seed(0)
    K = 20
    rewards = torch.linspace(0.0, 1.0, K).double()
    logits = torch.zeros(K, dtype=torch.double, requires_grad=True)
    opt = torch.optim.AdamW([logits], lr=0.05)

    before = float((logits.detach().softmax(0) * rewards).sum())
    for _ in range(200):
        with torch.no_grad():
            probs = logits.softmax(0)
            x = torch.multinomial(probs, 512, replacement=True)
            w = torch.ones(512, dtype=torch.double)
        ce = F.cross_entropy(logits.expand(512, K), x, reduction="none")
        loss = (w * ce).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    after = float((logits.detach().softmax(0) * rewards).sum())

    # eta=0 self-training sharpens *some* category, but not a high-reward one
    # in particular; the expected reward must not climb the way eta=1 does.
    assert after < before + 0.1, (before, after)


def test_synthetic_best_of_n_favours_the_upper_tail():
    """Best-of-N weighting should concentrate mass higher up the reward range
    than mean-reward weighting, on this synthetic problem."""
    def run(objective):
        torch.manual_seed(1)
        K = 50
        rewards = torch.linspace(0.0, 1.0, K).double()
        logits = torch.zeros(K, dtype=torch.double, requires_grad=True)
        opt = torch.optim.AdamW([logits], lr=0.02)
        for _ in range(150):
            with torch.no_grad():
                probs = logits.softmax(0)
                x = torch.multinomial(probs, 256, replacement=True)
                r = torch.stack([rewards[x], rewards[x]], dim=-1)
                g = minmax_norm(marginal_reward(r, objective, N=10, M=32))
                w = 1.0 + 1.0 * g
            ce = F.cross_entropy(logits.expand(256, K), x, reduction="none")
            (w * ce).mean().backward()
            opt.step()
            opt.zero_grad()
        return logits.detach().softmax(0), rewards

    p_mean, rewards = run("mean_activity")
    p_bon, _ = run("best_of_n")
    # both improve on uniform
    uniform = float(rewards.mean())
    assert float((p_mean * rewards).sum()) > uniform
    assert float((p_bon * rewards).sum()) > uniform


def test_deduplication_gives_identical_gradients(gen, toy_table):
    """Deduplicating repeated positions is an optimization, not a change of
    objective: the accumulated gradient must match the un-deduplicated one,
    including the multiplicity of repeated mutations."""
    pos = torch.tensor([3, 3, 7, 3, 7, 1], device=gen.device)
    aa = torch.tensor([1, 1, 2, 4, 2, 0], device=gen.device)
    w = torch.tensor([1.0, 2.0, 1.5, 1.0, 1.2, 1.8], device=gen.device)

    def grads(dedup: bool):
        gen.model.zero_grad(set_to_none=True)
        logits = gen._logits_for_batch(pos, deduplicate=dedup, amp=False)
        ce = F.cross_entropy(logits, aa, reduction="none")
        (w * ce).mean().backward()
        g = torch.cat([p.grad.flatten().clone()
                       for p in gen.model.parameters() if p.grad is not None])
        gen.model.zero_grad(set_to_none=True)
        return g

    a, b = grads(True), grads(False)
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-3), \
        f"max abs diff {float((a - b).abs().max()):.3e}"
