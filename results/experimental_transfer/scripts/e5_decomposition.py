"""Experiment E5 -- why the gap grows with the screening budget.

This is the theoretical half of the study, and every claim below is labelled
by what kind of claim it is.

EXACT IDENTITY (1).  For a random variable supported on [a, b] with CDF F, the
expected maximum of N i.i.d. draws is

    J_N(F) = E[max of N draws] = a + integral_a^b [1 - F(t)^N] dt.

EXACT IDENTITY (2).  Hence for two laws on the SAME support [a, b], with CDFs
F_pred and F_true,

    J_N(F_pred) - J_N(F_true) = integral_a^b [F_true(t)^N - F_pred(t)^N] dt.

This is the brief's decomposition.  It is an identity, not an approximation,
and it holds for every N.  Note what it does and does not say: it is a
statement about two CDFs on a shared axis, so it is only meaningful once the
predicted and measured rewards have been placed on a common scale.  Two
scalings are reported -- min-max (the one the rest of the study uses) and the
population-quantile transform -- because the decomposition's *regional*
attribution depends on the scaling even though the total does not.

EXACT IDENTITY (3), the sensitivity relation.  Differentiating J_N with
respect to the CDF value at a point r,

    |delta J_N / delta F(r)| = N * F(r)^(N-1).

The same factor governs how strongly J_N responds to *learning* that shifts
probability mass at r, and how strongly it responds to *prediction error* in
F at r.  That is the structural claim: the sensitivity of Best-of-N to
exceptional candidates and its sensitivity to upper-tail prediction error are
the same quantity.  Verified here by finite differences, not assumed.

EMPIRICAL OBSERVATION.  Where the discrepancy actually accumulates, and how
that moves with N, is measured from the real OXDA CDFs.

NOT CLAIMED.  That increasing N necessarily increases the total error.  The
integrand is a difference of two N-th powers and can take either sign; whether
the total grows is an empirical matter and is reported as such.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import common_e as C

N_GRID = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
N_REGIONS = 10
RUNS = {
    "pretrained": "full_base_esm2",
    "mean_activity": "meanact_eta100",
    "best_of_n": "bon_eta100_seed42",
}


def cdf_on_grid(p: np.ndarray, v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """F(t) = P(V <= t) evaluated on `grid`, for the atomic law (p, v)."""
    order = np.argsort(v, kind="mergesort")
    v_s, p_s = v[order], p[order] / p.sum()
    cum = np.cumsum(p_s)
    # searchsorted 'right' gives the count of atoms with value <= t
    idx = np.searchsorted(v_s, grid, side="right") - 1
    out = np.where(idx >= 0, cum[np.clip(idx, 0, None)], 0.0)
    return np.clip(out, 0.0, 1.0)


def expected_max_from_cdf(F: np.ndarray, grid: np.ndarray, n: int,
                          a: float) -> float:
    """J_N via identity (1), by trapezoid on a fine grid."""
    return float(a + np.trapezoid(1.0 - F ** n, grid))


def main() -> None:
    labels = C.load_labels()
    scale = C.measured_scale(labels)
    base = C.load_distribution(C.PRETRAINED_RUN)
    pops = C.populations(labels, base.index)
    held = pops[C.P_HELD]

    a_meas = C.minmax(labels.loc[held, "activity_measured"].to_numpy(float),
                      scale["activity_measured_min"], scale["activity_measured_max"])
    a_pred = base.loc[held, "activity_normalized"].to_numpy(float)

    # Quantile scaling: map each variable through its own population CDF, so
    # both live on [0,1] with identical marginals.  Under this scaling any
    # remaining discrepancy is purely about WHICH variants carry mass.
    from scipy.stats import rankdata
    q_meas = (rankdata(a_meas) - 0.5) / len(a_meas)
    q_pred = (rankdata(a_pred) - 0.5) / len(a_pred)

    scalings = {"minmax": (a_pred, a_meas), "quantile": (q_pred, q_meas)}

    rows, verif = [], []
    for scaling, (vp, vt) in scalings.items():
        lo = float(min(vp.min(), vt.min()))
        hi = float(max(vp.max(), vt.max()))
        grid = np.linspace(lo, hi, 20001)

        for method, run in RUNS.items():
            d = C.load_distribution(run)
            p, cov = C.restrict(d, held)

            F_pred = cdf_on_grid(p, vp, grid)
            F_true = cdf_on_grid(p, vt, grid)

            for n in N_GRID:
                # --- identity (1): grid integral vs the exact estimator ---
                j_pred_grid = expected_max_from_cdf(F_pred, grid, n, lo)
                j_true_grid = expected_max_from_cdf(F_true, grid, n, lo)
                j_pred_exact = C.exact_expected_max(p, vp, n)
                j_true_exact = C.exact_expected_max(p, vt, n)
                verif.append(dict(
                    scaling=scaling, method=method, N=n,
                    check="identity_1_expected_max_from_cdf",
                    exact_predicted=j_pred_exact, grid_predicted=j_pred_grid,
                    abs_err_predicted=abs(j_pred_grid - j_pred_exact),
                    exact_experimental=j_true_exact, grid_experimental=j_true_grid,
                    abs_err_experimental=abs(j_true_grid - j_true_exact)))

                # --- identity (2): the gap as an integral of the CDF difference ---
                integrand = F_true ** n - F_pred ** n
                total = float(np.trapezoid(integrand, grid))
                gap_direct = j_pred_exact - j_true_exact
                verif.append(dict(
                    scaling=scaling, method=method, N=n,
                    check="identity_2_gap_decomposition",
                    exact_predicted=gap_direct, grid_predicted=total,
                    abs_err_predicted=abs(total - gap_direct),
                    exact_experimental=np.nan, grid_experimental=np.nan,
                    abs_err_experimental=np.nan))

                # --- where does the discrepancy live? ---
                # Regions are equal-width slices of the shared reward axis.
                # They are sliced by INDEX, not by comparing grid values to
                # edge values: the grid is built so that each edge is exactly a
                # grid point, but a float comparison can still drop a boundary
                # point from both neighbouring masks, losing a whole trapezoid
                # panel.  Slicing by index makes the regional contributions sum
                # to the total exactly (verify_e.py asserts this).
                per = (len(grid) - 1) // N_REGIONS
                edges = np.linspace(lo, hi, N_REGIONS + 1)
                for r in range(N_REGIONS):
                    sl = slice(r * per, (r + 1) * per + 1)
                    m = sl
                    contrib = float(np.trapezoid(integrand[sl], grid[sl]))
                    rows.append(dict(
                        scaling=scaling, method=method, population=C.P_HELD,
                        n_eval_candidates=len(held),
                        probability_mass_on_population=cov, N=n,
                        region=r + 1, region_lo=edges[r], region_hi=edges[r + 1],
                        contribution=contrib,
                        contribution_share=contrib / total if total != 0 else np.nan,
                        mean_F_true=float(F_true[m].mean()),
                        mean_F_pred=float(F_pred[m].mean()),
                        mean_sensitivity_weight=float(
                            (n * F_true[m] ** (n - 1)).mean()),
                        total_gap=total,
                        predicted_best_at_n=j_pred_exact,
                        experimental_best_at_n=j_true_exact))

    dec = pd.DataFrame(rows)
    C.write_table(dec, "error_decomposition.csv")
    ver = pd.DataFrame(verif)
    C.write_table(ver, "decomposition_verification.csv")

    # ---- identity (3): sensitivity, by finite differences ----
    print("\n== E5 identity (3): |dJ_N/dF(r)| = N F(r)^(N-1), complex-step check ==")
    rng = np.random.default_rng(5)
    d = C.load_distribution(RUNS["best_of_n"])
    p, _ = C.restrict(d, held)
    v = a_meas
    order = np.argsort(v, kind="mergesort")
    v_s, p_s = v[order], p[order]
    starts = np.flatnonzero(np.r_[True, v_s[1:] != v_s[:-1]])
    vals = v_s[starts]
    mass = np.add.reduceat(p_s, starts)
    cdf = np.clip(np.cumsum(mass), 0, 1); cdf[-1] = 1.0
    # In the discrete case J_N = sum_k v_k (F_k^N - F_{k-1}^N) depends on F_k
    # through v_k F_k^N and -v_{k+1} F_k^N, so
    #     dJ_N/dF_k = -N F_k^(N-1) (v_{k+1} - v_k),
    # i.e. the magnitude is N F_k^(N-1) scaled by the atom spacing, and the
    # sign is negative: pushing mass below a threshold can only lower the
    # expected maximum.  Both the magnitude and that sign are checked.
    #
    # Differentiation method: the complex step.  J_N is a polynomial in the
    # CDF values, hence entire, so for a purely imaginary perturbation
    #     dJ_N/dF_k = Im[ J_N(F_k + i h) ] / h
    # exactly, up to rounding on the imaginary part alone.  Unlike a finite
    # difference it never subtracts two nearly equal numbers, which matters
    # here because at N = 1000 the true derivative is ~1e-3 while J_N itself is
    # ~0.4; a central difference at that scale measures mostly cancellation
    # error (it gave relative errors up to 0.8 before this was switched).
    #
    # Atoms are only eligible where F_k^(N-1) has not underflowed: for N = 1000
    # and F_k = 0.5 the analytic value is 2^-999, so nothing can be verified
    # there.  Eligibility is decided from the analytic scale alone, never from
    # the numerical result.
    sens_rows = []
    def jn_complex(c, n):
        prev = np.r_[np.complex128(0.0), c[:-1]]
        return complex((vals * (c ** n - prev ** n)).sum())

    H = 1e-30
    for n in (1, 2, 10, 100, 1000):
        log_w = (n - 1) * np.log(np.clip(cdf, 1e-300, 1.0))
        eligible = np.flatnonzero((log_w[:-1] > -25.0)
                                  & (mass[:-1] > 1e-9)
                                  & (np.diff(vals) > 1e-9))
        if eligible.size == 0:
            continue
        pick = rng.choice(eligible, size=min(6, eligible.size), replace=False)
        for k in pick:
            cz = cdf.astype(np.complex128)
            cz[k] += 1j * H
            num = jn_complex(cz, n).imag / H
            ana = -n * cdf[k] ** (n - 1) * (vals[k + 1] - vals[k])
            sens_rows.append(dict(
                N=n, atom=int(k), F_at_r=float(cdf[k]),
                atom_spacing=float(vals[k + 1] - vals[k]),
                numerical=num, analytic=ana,
                magnitude_numerical=abs(num), magnitude_analytic=abs(ana),
                sign_agrees=bool(np.sign(num) == np.sign(ana)),
                abs_err=abs(num - ana),
                rel_err=abs(num - ana) / max(abs(ana), 1e-300)))
    sens = pd.DataFrame(sens_rows)
    C.write_table(sens, "sensitivity_identity.csv")
    print(sens.groupby("N").agg(n_atoms=("atom", "size"),
                                max_rel_err=("rel_err", "max"),
                                all_signs_agree=("sign_agrees", "all"),
                                mean_F=("F_at_r", "mean")).to_string())

    # ---- console summary ----
    print("\n== E5 identity (2): gap decomposition, max |grid - exact| ==")
    g = ver[ver.check == "identity_2_gap_decomposition"]
    print(f"  {g.abs_err_predicted.max():.3e} over "
          f"{len(g)} (scaling, method, N) combinations")
    g1 = ver[ver.check == "identity_1_expected_max_from_cdf"]
    print(f"== E5 identity (1): J_N from CDF, max |grid - exact| ==")
    print(f"  predicted {g1.abs_err_predicted.max():.3e}   "
          f"experimental {g1.abs_err_experimental.max():.3e}")

    print("\n== Where the discrepancy accumulates (minmax scaling, best_of_n) ==")
    sub = dec[(dec.scaling == "minmax") & (dec.method == "best_of_n")]
    piv = sub.pivot_table(index="region", columns="N", values="contribution_share")
    print("share of the total gap contributed by each reward region:")
    print(piv[[1, 10, 100, 1000]].to_string(float_format=lambda v: f"{v:+.3f}"))

    print("\ntotal gap (predicted Best@N minus experimental Best@N), minmax:")
    t = dec[dec.scaling == "minmax"].groupby(["method", "N"]).total_gap.first().unstack()
    print(t.to_string(float_format=lambda v: f"{v:+.4f}"))

    print("\nSensitivity weight N*F^(N-1) concentrates upward with N "
          "(mean over each region, best_of_n, minmax):")
    w = sub.pivot_table(index="region", columns="N", values="mean_sensitivity_weight")
    print(w[[1, 10, 100, 1000]].to_string(float_format=lambda v: f"{v:9.3f}"))


if __name__ == "__main__":
    main()
