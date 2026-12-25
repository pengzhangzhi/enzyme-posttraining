"""G2: compare reward representations on DEV, out-of-sample.

Primary metric (PROTOCOL.md §4.1): 5-fold cross-validated
`affine_optimal_mse` within DEV.  Each map is refit on 4/5 of DEV and scored
on the held-out fifth, so flexible maps (isotonic has ~40 knots) pay for their
capacity.  The affine identification is not optional: `train.py`'s weights are
invariant to `r -> a*r + b` for `a > 0`, so a representation's location and
scale are unobservable to training and must be optimised out before
representations are compared.

Secondary metrics: per-bin conditional bias, mean absolute calibration error,
and pairwise ranking accuracy (AUC) between measured quintiles.  The last is
*identical* for every monotone representation by construction -- reported
precisely so that this is visible rather than claimed.

Also exports the fitted map shapes, which is where the scientific content is:
the conditional mean is **convex** in the low score range, so the calibrated
reward compresses differences among poor candidates.

Outputs
-------
tables/calibration_comparison.csv   one row per representation
tables/calibration_curve.csv        the fitted maps on a common score grid
tables/selected_method.json         the §5 selection rule's verdict
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

import common_g as C

N_CV = 5


def main() -> None:
    print("G2  reward-representation comparison on DEV")
    oof = C.oof_scores()
    dev = oof[oof.role == "dev"]
    s = dev.score.to_numpy(dtype=np.float64)
    v = dev.v.to_numpy(dtype=np.float64)
    n = s.size
    var_v = float(v.var(ddof=0))
    print(f"  n = {n}, Var(measured) = {var_v:.6f}")

    folds = C.kfold_indices(n, N_CV, C.SEED)
    full = C.fit_calibrators(s, v)

    # Measured quintiles, for the ranking-accuracy secondary metric.
    q = C.region_of(v, C.region_edges(v, 5))

    rows = []
    sq_by_method: dict[str, np.ndarray] = {}
    for name in C.METHODS_POST:
        # ---- out-of-sample: refit per CV fold, score on the held-out fifth
        oos_sq, oos_n = [], 0
        for f in folds:
            mask = np.ones(n, bool)
            mask[f] = False
            fit = C.fit_calibrators(s[mask], v[mask])[name]
            r_tr = C.apply_calibrator(fit, s[mask])
            r_te = C.apply_calibrator(fit, s[f])
            # The affine rescaling is part of the map and must also be learned
            # on the training part only, else the held-out fifth leaks.
            if r_tr.std(ddof=0) < 1e-12:
                pred = np.full(f.size, v[mask].mean())
            else:
                a, b = np.polyfit(r_tr, v[mask], 1)
                pred = (a * r_te + b) if a > 0 else np.full(f.size, v[mask].mean())
            oos_sq.append(pd.Series((v[f] - pred) ** 2, index=f))
            oos_n += f.size
        assert oos_n == n
        # Keep rows in a common order so methods can be compared *paired*.
        oos_sq = pd.concat(oos_sq).sort_index().to_numpy()
        sq_by_method[name] = oos_sq
        mse_oos = float(oos_sq.mean())
        lo, hi = C.boot_ci(oos_sq, np.mean, n_boot=C.BOOT, seed=C.SEED)

        # ---- in-sample, for the optimism gap
        r_full = C.apply_calibrator(full[name], s)
        mse_in = C.affine_optimal_mse(r_full, v)

        # Per-bin bias needs more distinct levels than bins; a coarse
        # representation is exactly calibrated on its own levels by
        # construction, so the quantity is undefined rather than zero.
        bias = (C.conditional_bias(r_full, v)
                if np.unique(r_full).size > C.N_BINS else None)
        off_auc = [C.auc(r_full[q == i], r_full[q == j])
                   for i in range(5) for j in range(5) if j == i + 1]
        rows.append({
            "method": name, "label": C.METHOD_LABELS[name],
            "n_levels": int(np.unique(r_full).size),
            "monotone_in_score": bool(_is_monotone(full[name], s)),
            "mse_oos": mse_oos, "mse_oos_lo": lo, "mse_oos_hi": hi,
            "r2_oos": 1.0 - mse_oos / var_v,
            "mse_in_sample": mse_in,
            "optimism": mse_in - mse_oos,
            "calibration_error": C.calibration_error(r_full, v),
            "max_abs_conditional_bias": (float(np.nanmax(np.abs(bias)))
                                         if bias is not None else np.nan),
            "auc_adjacent_measured_quintiles": float(np.mean(off_auc)),
            "auc_bottom_vs_top_measured": C.auc(r_full[q == 0], r_full[q == 4]),
            "population": "dev", "independence": "variants, out_of_sample",
        })

    cmp = pd.DataFrame(rows)
    C.write_table(cmp, "calibration_comparison.csv")
    print("\n  method                 levels mono  MSE_oos   95% CI              R2_oos  "
          "cal.err  AUC bot-top")
    for r in rows:
        print(f"    {r['label']:22s} {r['n_levels']:5d}  {str(r['monotone_in_score'])[0]}   "
              f"{r['mse_oos']:.6f}  [{r['mse_oos_lo']:.6f},{r['mse_oos_hi']:.6f}]  "
              f"{r['r2_oos']:+.4f}  {r['calibration_error']:.5f}  "
              f"{r['auc_bottom_vs_top_measured']:.4f}")

    # ------------------------------------------- paired comparison vs original
    # The marginal CIs above overlap heavily because Var(measured) dominates
    # the between-method difference.  Every method is scored on the *same*
    # 5109 rows, so the informative comparison is paired: bootstrap the
    # per-variant difference in squared error.
    base = sq_by_method["original"]
    prs = []
    for name in C.METHODS_POST:
        d = sq_by_method[name] - base
        lo, hi = C.boot_ci(d, np.mean, n_boot=C.BOOT, seed=C.SEED + 5)
        prs.append({
            "method": name, "label": C.METHOD_LABELS[name],
            "delta_mse_vs_original": float(d.mean()),
            "delta_lo": lo, "delta_hi": hi,
            "improves": bool(hi < 0.0), "worsens": bool(lo > 0.0),
            "frac_variants_improved": float((d < 0).mean()),
            "population": "dev", "independence": "variants, out_of_sample, paired",
        })
    C.write_table(pd.DataFrame(prs), "calibration_paired.csv")
    print("\n  paired difference in out-of-sample MSE vs the original reward:")
    for r in prs:
        tag = "better" if r["improves"] else ("worse" if r["worsens"] else "indistinguishable")
        print(f"    {r['label']:22s} {r['delta_mse_vs_original']:+.3e} "
              f"[{r['delta_lo']:+.3e},{r['delta_hi']:+.3e}]  {tag}")

    # ---- the invariance identity, checked rather than asserted
    d_lin = abs(cmp.set_index("method").loc["original", "mse_oos"]
                - cmp.set_index("method").loc["linear", "mse_oos"])
    print(f"\n  |MSE(original) - MSE(linear)| = {d_lin:.3e}  "
          "(must be ~0: they are the same method modulo an affine map)")
    assert d_lin < 1e-12, "affine-invariance identity violated"

    # ------------------------------------------------- selection rule §5
    # The pre-registered pool: the six §4 representations, minus the
    # reference and its null control.  `lsc_paper` was added after the
    # literature review and is deliberately *not* eligible.
    pool = cmp[cmp.method.isin(C.METHODS)
               & ~cmp.method.isin(["original", "linear"])].sort_values("mse_oos")
    best = pool.iloc[0]
    runner = pool.iloc[1]
    selected = str(best.method)
    if float(runner.mse_oos) - float(best.mse_oos) <= 1e-5:
        order = {m: i for i, m in enumerate(C.METHODS)}
        tied = pool[pool.mse_oos <= float(best.mse_oos) + 1e-5]
        selected = min(tied.method, key=lambda m: order[m])
    ref = float(cmp.set_index("method").loc["original", "mse_oos"])
    verdict = {
        "selected_method": selected,
        "selection_metric": "5-fold cross-validated affine_optimal_mse on DEV",
        "selection_rule": "PROTOCOL.md section 5, fixed before any EVAL number existed",
        "candidates_considered": [m for m in C.METHODS
                                  if m not in ("original", "linear")],
        "excluded_post_hoc_arms": ["lsc_paper"],
        "mse_oos": {r["method"]: r["mse_oos"] for r in rows},
        "reference_original_mse_oos": ref,
        "beats_original": bool(float(best.mse_oos) < ref),
        "n_dev": int(n),
        "note": ("`original` and `linear` are excluded as the reference and its "
                 "null control; their MSE is identical by the affine invariance "
                 "of the training weights."),
    }
    C.dump_json(verdict, C.TABLES / "selected_method.json")
    print(f"\n  SELECTED (pre-registered rule): {selected}  "
          f"[MSE {float(best.mse_oos):.6f} vs original {ref:.6f}]")

    # ---------------------------------------------------- map shapes
    grid = np.linspace(float(s.min()), float(s.max()), 400)
    curve = {"score": grid}
    for name in C.METHODS_POST:
        r = C.apply_calibrator(full[name], grid)
        # Put every map on the measured scale via its own affine fit, purely so
        # the shapes are visually comparable; training never sees this step.
        r_dev = C.apply_calibrator(full[name], s)
        if r_dev.std(ddof=0) > 1e-12:
            a, b = np.polyfit(r_dev, v, 1)
            if a > 0:
                r = a * r + b
        curve[name] = r
    C.write_table(pd.DataFrame(curve).assign(
        population="dev",
        independence="fitted map evaluated on a grid; not a sample"),
        "calibration_curve.csv")

    C.dump_json({k: val for k, val in full.items()},
                C.TABLES / "fitted_calibrators.json")

    # Convexity of the conditional mean in the low score range: the finding
    # that makes the calibrated reward behave unlike the F-based intuition.
    rel = C.read_table("dev_reliability.csv")
    sl = np.diff(rel.measured_mean.to_numpy()) / np.diff(rel.score_mean.to_numpy())
    print("\n  local slope of the conditional mean, decile to decile:")
    print("    " + "  ".join(f"{x:.3f}" for x in sl))
    print(f"    bottom third mean slope {sl[:3].mean():.4f} vs top third "
          f"{sl[-3:].mean():.4f}  -> the map is {'convex' if sl[:3].mean() < sl[-3:].mean() else 'concave'} "
          "in the low range")

    print("\nG2 done.")


def _is_monotone(spec: dict, s: np.ndarray) -> bool:
    grid = np.linspace(float(s.min()), float(s.max()), 2000)
    r = C.apply_calibrator(spec, grid)
    return bool(np.all(np.diff(r) >= -1e-12))


if __name__ == "__main__":
    main()
