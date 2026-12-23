#!/usr/bin/env python3
"""Does the preference-averaged best-of-N weighting ascend J_N?

Companion to `policy_gradient_check.py` (Experiment 6), for the newly proposed
objective.  Everything is enumerated exactly on a small categorical, so no
quantity here is sampled.

What is and is not claimed
-------------------------
`policy_gradient_check.py` establishes that a descent step on the reward-
weighted CE loss is exactly an ascent step on `E_p[g]`, for ANY detached `g`:

    grad L = -(eta / (b - a)) * grad E_p[g]

That identity is about the *weighting mechanism* and is already verified.  It
says nothing about whether `E_p[g]` is the thing we want.  The open question
for a best-of-N-style reward is different:

    g(x) = E_alpha E_ref[ max(0, s_alpha(x) - max_j s_alpha(ref_j)) ]

is the expected marginal contribution of `x` to a pool.  It looks like a
heuristic -- the reference pool is itself drawn from `p`, which is not
differentiated through -- so whether ascending `E_p[g]` ascends `J_N(p)` has to
be measured rather than assumed.

Measured result: it is not a heuristic.  This script finds

    grad J_N(p) = N * grad E_p[g]                  (verified, see below)

to cosine 1.0 and ratio N to 4+ digits, for every N and every trial.  The
factor `N` is the number of interchangeable pool slots that `x` could occupy,
and Adam's scale invariance absorbs it, so the weighting ascends `J_N` along
exactly the right direction.  The same argument applies to the existing scalar
`best_of_n` objective, of which this is the preference-averaged generalisation.

Combined with the identity verified in `policy_gradient_check.py`
(`grad L = -(eta / (b - a)) * grad E_p[g]`, for any detached `g`), a descent
step on the reward-weighted CE loss is an ascent step on `J_N` itself.

Reference-pool expectations are computed exactly from the order statistics,
not sampled:

    E[(s - M)^+] = sum_{v < s} (s - v) * ( F(v)^(N-1) - F(v^-)^(N-1) )

for `M` the max of `N-1` i.i.d. draws.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import metrics  # noqa: E402


def exact_pref_reward(p: torch.Tensor, r: torch.Tensor, N: int,
                      n_alpha: int) -> torch.Tensor:
    """g(x) for every x in the support, with the reference pool integrated out.

    `p` is treated as a constant here, matching the detached weight in training.
    """
    p = p.detach().double()
    alphas = torch.linspace(0.0, 1.0, n_alpha, dtype=torch.float64)
    g = torch.zeros(r.shape[0], dtype=torch.float64)
    for a in alphas:
        s = a * r[:, 0] + (1.0 - a) * r[:, 1]
        order = torch.argsort(s)
        s_sorted, p_sorted = s[order], p[order]
        cdf = torch.cumsum(p_sorted, 0)
        cdf_prev = torch.cat([cdf.new_zeros(1), cdf[:-1]])
        # P(M = s_sorted[j]) for M the max of N-1 i.i.d. draws
        pm = cdf.pow(N - 1) - cdf_prev.pow(N - 1)
        # E[(s_i - M)^+] = sum_j (s_i - s_j)^+ * pm[j]
        diff = (s_sorted[:, None] - s_sorted[None, :]).clamp(min=0.0)
        g = g + (diff * pm[None, :]).sum(1)[torch.argsort(order)]
    return g / n_alpha


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--K", type=int, default=6, help="support size")
    ap.add_argument("--N", type=int, nargs="*", default=[2, 5, 10])
    ap.add_argument("--n-alpha", type=int, default=101)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--out", default="results/pref_gradient_check.json")
    a = ap.parse_args()

    torch.manual_seed(0)
    records = []
    print(f"enumerated categorical, K={a.K}, n_alpha={a.n_alpha}\n")
    print(f"{'N':>4} {'trial':>6} {'cos(gradE[g], gradJ_N)':>24} "
          f"{'||gradE[g]||':>14} {'||gradJ_N||':>13} {'ratio':>9} "
          f"{'|dJ-N*dg|/|dJ|':>12}")
    for N in a.N:
        for t in range(a.trials):
            logits = torch.randn(a.K, dtype=torch.float64, requires_grad=True)
            r = torch.rand(a.K, 2, dtype=torch.float64)

            p = torch.softmax(logits, 0)
            # exact J_N(p), differentiated through the closed form
            jn = metrics.preference_averaged_best_of_n(
                p, r, N=N, n_alpha=a.n_alpha)["preference_averaged_best_of_n"]
            # metrics returns a float, so recompute differentiably
            alphas, V = metrics.preference_curve_best_of_n(
                p, r, N=N, n_alpha=a.n_alpha)
            j_t = torch.trapezoid(V, alphas)
            grad_j, = torch.autograd.grad(j_t, logits, retain_graph=True)

            # grad E_p[g] with g detached (the quantity training ascends)
            g = exact_pref_reward(p, r, N=N, n_alpha=a.n_alpha)
            grad_g, = torch.autograd.grad(
                (torch.softmax(logits, 0) * g).sum(), logits)

            cos = float(torch.nn.functional.cosine_similarity(
                grad_g.flatten(), grad_j.flatten(), dim=0))
            assert abs(float(j_t) - jn) < 1e-9, (float(j_t), jn)
            # the scale relation: grad J_N == N * grad E_p[g]
            ratio = float(grad_j.norm() / grad_g.norm())
            resid = float((grad_j - N * grad_g).norm() / grad_j.norm())
            print(f"{N:>4} {t:>6} {cos:>24.6f} "
                  f"{grad_g.norm():>14.6e} {grad_j.norm():>13.6e} "
                  f"{ratio:>9.5f} {resid:>12.3e}")
            records.append({"N": N, "trial": t, "cosine": cos,
                            "grad_g_norm": float(grad_g.norm()),
                            "grad_J_norm": float(grad_j.norm()),
                            "norm_ratio": ratio, "rel_residual_vs_N": resid,
                            "J_N": float(j_t)})
        cs = [x["cosine"] for x in records if x["N"] == N]
        print(f"     -> N={N}: cosine min {min(cs):.6f} mean "
              f"{sum(cs)/len(cs):.6f}\n")

    allc = [x["cosine"] for x in records]
    allr = [x["rel_residual_vs_N"] for x in records]
    print(f"overall cosine: min {min(allc):.6f}  mean {sum(allc)/len(allc):.6f}")
    print(f"max relative residual of  grad J_N == N * grad E_p[g]:  {max(allr):.3e}")
    print("=> the weighting ascends J_N exactly, up to the scalar factor N,"
          "\n   which Adam's scale invariance absorbs.")
    out = ROOT / a.out
    out.write_text(json.dumps(
        {"K": a.K, "n_alpha": a.n_alpha, "records": records,
         "cosine_min": min(allc), "cosine_mean": sum(allc)/len(allc),
         "max_rel_residual_vs_N": max(allr)}, indent=2))
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
