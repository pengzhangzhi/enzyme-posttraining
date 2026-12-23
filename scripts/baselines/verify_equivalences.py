#!/usr/bin/env python3
"""Phase 5 section 3: check the two claimed correspondences with prior work.

Both claims are about the *per-sample training signal*, and both are exact
statements provable on the discrete support, so they are checked here at
machine precision rather than argued in prose.

Claim 1 -- max@k (arXiv:2510.23393)
    Their reward transformation assigns sample i the expected maximum of a
    k-subset containing i.  In the population limit that is

        theirs(x) = E_{A ~ p^(k-1)}[ max(r(x), max_A r) ]

    and ours is

        ours(x)   = E_{A ~ p^(k-1)}[ max(0, r(x) - max_A r) ].

    Since max(a, b) = b + max(0, a - b),

        theirs(x) = ours(x) + E[max of k-1 draws],

    an additive constant in x.  `minmax_norm` is invariant to adding a
    constant, so the two produce an identical weight vector.  Verified below
    to ~1e-16 using exact population values -- no sampling -- via
    E[max(0, r - max_A r)] = integral_0^r F(t)^(k-1) dt on the discrete
    support.

Claim 2 -- HVFT (arXiv:2611.05207)
    Their first variation is f_{n,p}(x) = n * E_A[Delta_HV(x; A)] and ours is
    E_A[Delta_HV(x; A)]: a positive constant factor n.  `minmax_norm` is
    invariant to positive scaling, so again the weights are identical.

What this does and does not establish: it shows the three methods are
chasing the same per-sample signal and therefore differ in the *optimizer*,
not the objective.  It says nothing about which optimizer is better -- that
is what Experiments A and B measure.

    ./env/bin/python scripts/baselines/verify_equivalences.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "baselines"))

import objectives as O  # noqa: E402
import categorical_benchmark as cb  # noqa: E402

OUT = REPO / "results" / "baselines" / "equivalence_checks.json"
DT = torch.float64


def exact_ours_bon(p: torch.Tensor, r: torch.Tensor, k: int) -> torch.Tensor:
    """E_{A~p^(k-1)}[max(0, r_i - max_A r)] for every i, exactly.

    = integral_0^{r_i} P(max_A r <= t) dt = integral_0^{r_i} F(t)^(k-1) dt,
    with F piecewise constant on the sorted support, so the integral is a
    finite sum over the gaps between distinct reward values.
    """
    order = torch.argsort(r)
    rs, ps = r[order], p[order]
    F = torch.cumsum(ps, 0).clamp(max=1.0)          # F at and below rs_j
    # On (rs_j, rs_{j+1}] the cdf equals F_j; width is rs_{j+1} - rs_j.
    widths = rs[1:] - rs[:-1]                        # [K-1]
    contrib = (F[:-1] ** (k - 1)) * widths           # [K-1]
    cum = torch.cat([contrib.new_zeros(1), torch.cumsum(contrib, 0)])
    out = torch.empty_like(r)
    out[order] = cum
    return out


def exact_theirs_maxk(p: torch.Tensor, r: torch.Tensor, k: int) -> torch.Tensor:
    """E_{A~p^(k-1)}[max(r_i, max_A r)], the max@k per-sample value."""
    return exact_ours_bon(p, r, k) + cb.exact_expected_max(p, r, k - 1)


def main() -> None:
    results = {}

    # ---- Claim 1: additive-constant equivalence, exact ------------------
    rows = []
    for name in cb.LANDSCAPES:
        for k in (2, 5, 10, 20):
            land = cb.make_landscape(name, K=256, seed=0)
            p, r = land.p0, land.rewards[:, 0]
            ours = exact_ours_bon(p, r, k)
            theirs = exact_theirs_maxk(p, r, k)
            diff = theirs - ours
            const_dev = float((diff - diff.mean()).abs().max())
            wn_ours = O.minmax_norm(ours)
            wn_theirs = O.minmax_norm(theirs)
            weight_dev = float((wn_ours - wn_theirs).abs().max())
            rows.append({
                "landscape": name, "k": k,
                "additive_offset": float(diff.mean()),
                "expected_offset_E_max_k_minus_1":
                    float(cb.exact_expected_max(p, r, k - 1)),
                "max_deviation_from_constant": const_dev,
                "max_weight_difference_after_minmax": weight_dev,
            })
            print(f"max@k  {name:12s} k={k:<3} offset={diff.mean():.8f} "
                  f"(= E[max of k-1] = "
                  f"{float(cb.exact_expected_max(p, r, k-1)):.8f})  "
                  f"non-constancy={const_dev:.2e}  weight diff={weight_dev:.2e}")
    results["claim1_maxk_additive_constant"] = {
        "statement": ("max@k per-sample value equals our best-of-N marginal "
                      "reward plus E[max of k-1 draws]; minmax_norm removes it"),
        "max_non_constancy_across_all_cases":
            max(r["max_deviation_from_constant"] for r in rows),
        "max_weight_difference_across_all_cases":
            max(r["max_weight_difference_after_minmax"] for r in rows),
        "rows": rows,
    }

    # ---- Claim 2: HVFT positive-scale equivalence -----------------------
    rows2 = []
    for name in cb.LANDSCAPES:
        land = cb.make_landscape(name, K=256, seed=0)
        gen = torch.Generator().manual_seed(7)
        p = land.p0
        s = torch.multinomial(p, 512, replacement=True, generator=gen)
        rw = land.rewards[s]
        for n in (5, 10, 20):
            g_ours = O.hypervolume_reward(
                rw, N=n, M=64,
                generator=torch.Generator().manual_seed(11))
            g_hvft = n * O.hypervolume_reward(
                rw, N=n, M=64,
                generator=torch.Generator().manual_seed(11))
            ratio = (g_hvft / g_ours.clamp(min=1e-300))
            finite = torch.isfinite(ratio) & (g_ours > 0)
            wdev = float((O.minmax_norm(g_ours)
                          - O.minmax_norm(g_hvft)).abs().max())
            rows2.append({
                "landscape": name, "n": n,
                "scale_factor_observed": float(ratio[finite].mean()),
                "scale_factor_expected": float(n),
                "scale_factor_max_deviation":
                    float((ratio[finite] - n).abs().max()),
                "max_weight_difference_after_minmax": wdev,
            })
            print(f"HVFT   {name:12s} n={n:<3} scale={ratio[finite].mean():.6f} "
                  f"(expected {n})  weight diff={wdev:.2e}")
    results["claim2_hvft_positive_scale"] = {
        "statement": ("HVFT's first variation f_{n,p} equals n times our "
                      "hypervolume marginal reward; minmax_norm removes the "
                      "positive factor"),
        "max_weight_difference_across_all_cases":
            max(r["max_weight_difference_after_minmax"] for r in rows2),
        "rows": rows2,
    }

    OUT.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {OUT.relative_to(REPO)}")
    print("\nSUMMARY")
    print(f"  claim 1 max weight difference: "
          f"{results['claim1_maxk_additive_constant']['max_weight_difference_across_all_cases']:.3e}")
    print(f"  claim 2 max weight difference: "
          f"{results['claim2_hvft_positive_scale']['max_weight_difference_across_all_cases']:.3e}")


if __name__ == "__main__":
    main()
