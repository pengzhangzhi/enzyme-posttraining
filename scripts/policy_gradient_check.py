#!/usr/bin/env python3
"""Experiment 6: how does reward-weighted CE relate to the policy gradient?

Verified on a small enumerated categorical, where every expectation can be
summed exactly instead of sampled.

Claim.  Training minimises  L = E_{x~p}[ w(x) * (-log p(x)) ]  with `w`
*detached*, where `w = 1 + eta * minmax_norm(g)`.  Writing `gn = (g - a)/(b - a)`
for fixed normalisation constants a, b:

    grad L = E[ w * grad(-log p) ]
           = Cov( w, grad(-log p) )            since E[grad(-log p)] = 0
           = (eta / (b - a)) * Cov( g, grad(-log p) )
           = -(eta / (b - a)) * E[ g * grad log p ]
           = -(eta / (b - a)) * grad E_p[g]     (REINFORCE)

So a *descent* step on the reward-weighted CE loss is exactly an *ascent* step
on E_p[g] -- the method is REINFORCE on the marginal reward, with the uniform
`1` contributing nothing and min-max supplying a positive scale factor
eta/(b-a).

This script checks each equality numerically.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def exact_grads(logits: torch.Tensor, g: torch.Tensor, eta: float):
    """Population gradients, summed exactly over the support."""
    K = logits.numel()
    p = torch.softmax(logits, 0)
    a, b = float(g.min()), float(g.max())
    gn = (g - a) / (b - a)
    w = 1.0 + eta * gn

    def per_x(fn):
        tot = torch.zeros_like(logits)
        for i in range(K):
            lp = torch.log_softmax(logits, 0)[i]
            gr, = torch.autograd.grad(lp, logits, retain_graph=True)
            tot = tot + p[i].detach() * fn(i) * gr
        return tot

    # grad of the training loss: E[w * grad(-log p)] = -E[w * grad log p]
    grad_loss = -per_x(lambda i: w[i].detach())
    # REINFORCE: grad E_p[g] = E[g * grad log p]
    grad_reinforce = per_x(lambda i: g[i])
    # the exact population gradient of E_p[g], by direct differentiation
    gradE, = torch.autograd.grad((torch.softmax(logits, 0) * g).sum(), logits)
    return grad_loss, grad_reinforce, gradE, (b - a)


def main() -> None:
    torch.manual_seed(0)
    print(f"{'K':>4} {'eta':>6}  {'cos(-gradL, gradE[g])':>22}  "
          f"{'||gradL|| / ||gradE||':>22}  {'eta/(b-a)':>11}  {'ratio err':>10}")
    for K in (5, 12, 40):
        for eta in (1.0, 3.0, 20.0, 100.0):
            logits = torch.randn(K, requires_grad=True)
            # a deliberately right-skewed reward, like the marginal objectives
            g = torch.rand(K).pow(6)
            gl, gr, gE, span = exact_grads(logits, g, eta)
            assert torch.allclose(gr, gE, atol=1e-6), "REINFORCE != grad E[g]"
            cos = float(torch.nn.functional.cosine_similarity(-gl, gE, dim=0))
            ratio = float(gl.norm() / gE.norm())
            pred = eta / span
            print(f"{K:>4} {eta:>6g}  {cos:>22.12f}  {ratio:>22.9f}  "
                  f"{pred:>11.6f}  {abs(ratio - pred) / pred:>10.2e}")

    print("\nChecks:")
    print("  cos(-grad L, grad E_p[g]) = 1  -> descent on the loss is ascent on E[g]")
    print("  ||grad L|| / ||grad E[g]|| = eta/(b-a) -> min-max sets the step scale")
    print("  REINFORCE estimator equals grad E_p[g] exactly (asserted above)")

    # The uniform component contributes nothing, at any eta.
    logits = torch.randn(9, requires_grad=True)
    g = torch.rand(9).pow(6)
    g1, _, _, _ = exact_grads(logits, g, 1.0)
    g2, _, _, _ = exact_grads(logits, g, 2.0)
    # grad L(eta) is linear in eta with zero intercept, since the `1` term is 0
    intercept = 2 * g1 - g2            # = grad L at eta = 0
    print(f"\n  ||grad L at eta=0|| = {float(intercept.norm()):.3e}  "
          f"(the uniform `1` has zero population gradient)")

    print("\n" + "=" * 72)
    print("Why eta is not simply a learning rate")
    print("=" * 72)
    adam_scale_invariance()
    eta_is_a_snr_knob()


def adam_scale_invariance() -> None:
    """Adam is invariant to a global rescaling of the loss."""
    def run(scale, steps=50, lr=1e-2):
        torch.manual_seed(0)
        x = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5]))
        opt = torch.optim.AdamW([x], lr=lr, weight_decay=0.0)
        for _ in range(steps):
            opt.zero_grad()
            (scale * (x ** 2).sum()).backward()
            opt.step()
        return x.detach().clone()
    d = float((run(1.0) - run(1000.0)).abs().max())
    print(f"\nAdamW with the loss scaled x1000: max |param diff| = {d:.2e}")
    print("  -> a global loss scale is normalised away entirely.")


def eta_is_a_snr_knob() -> None:
    """eta scales only the reward term, which Adam does NOT normalise away.

    The training gradient is  g_self + eta * g_reward,  where g_self has zero
    population mean (verified above) but non-zero per-batch variance.  Scaling
    only the second term changes their ratio, so eta controls signal-to-noise
    rather than step size.  Simulated here with a pure-noise term standing in
    for g_self and a signal-plus-noise term for g_reward.
    """
    D = 50
    torch.manual_seed(1)
    signal = torch.randn(D) * 0.1

    def sim(eta, steps=400, lr=1e-2, noise=1.0):
        torch.manual_seed(2)
        x = torch.nn.Parameter(torch.zeros(D))
        opt = torch.optim.AdamW([x], lr=lr, weight_decay=0.0)
        for _ in range(steps):
            opt.zero_grad()
            g_self = torch.randn(D) * noise              # zero mean, noise only
            g_reward = signal + torch.randn(D) * 0.1
            x.grad = g_self + eta * g_reward
            opt.step()
        return float(torch.nn.functional.cosine_similarity(
            x.detach(), -signal, dim=0))

    print("\nAlignment of the final parameters with the true signal direction,")
    print("with a zero-mean noise term present (higher is better):")
    for eta in (0.0, 1.0, 3.0, 20.0, 100.0):
        print(f"  eta = {eta:>5g}   cos = {sim(eta):+.4f}")
    print("\n  -> eta buys signal-to-noise, not step size, and it saturates.")


if __name__ == "__main__":
    main()
