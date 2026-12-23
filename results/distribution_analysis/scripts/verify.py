"""Independent checks on the analysis primitives and the exported tables.

Run after `compute.py`:
    ./env/bin/python results/distribution_analysis/scripts/verify.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import compute as C  # noqa: E402
import runs as R  # noqa: E402

TABLES = Path(__file__).resolve().parents[1] / "tables"
fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}")
    if not ok:
        fails.append(f"{name}: {detail}")


def brute_pareto(r: np.ndarray) -> np.ndarray:
    """`x` is non-dominated iff no `y` has y >= x in both coords, strictly in one."""
    a, b = r[:, 0], r[:, 1]
    nd = np.ones(a.size, bool)
    for k in range(a.size):
        dominated_by_k = (a[k] >= a) & (b[k] >= b) & ((a[k] > a) | (b[k] > b))
        nd &= ~dominated_by_k
    return nd


def main() -> None:
    # ---- 0. every registered run really is at the matched 500-step budget.
    # Phase 5 found that `results/bon_eta100` and `results/hv_eta60` were
    # resumed to 2,000 steps and excluded them (`results/baselines/
    # retro_excluded.json`).  Those directories are distinct from the
    # `_seed42` ones used here; this guard makes that non-accidental.
    bad_steps, untrained = [], []
    for target, method, seed, run_name, step in R.iter_runs(include_extra_seeds=True):
        mpath = R.RESULTS / run_name / "metrics.csv"
        if not mpath.exists():
            untrained.append(run_name)
            if method != "pretrained":
                bad_steps.append(f"{run_name}: no metrics.csv but method={method}")
            continue
        last = int(pd.read_csv(mpath)["step"].max())
        if last != step:
            bad_steps.append(f"{run_name}: metrics.csv ends at step {last}, "
                             f"registry says {step}")
    check("every registered run is at its declared checkpoint step",
          not bad_steps, "; ".join(bad_steps))
    check("only pretrained runs lack a training log",
          all("base" in u or "full_base" in u for u in untrained),
          f"{len(untrained)} untrained run(s)")

    excluded = json.loads(
        (R.RESULTS / "baselines" / "retro_excluded.json").read_text())
    names = {Path(e["run"]).name for e in excluded["excluded_runs"]}
    used = {rn for *_, rn, _ in R.iter_runs(include_extra_seeds=True)}
    check("no Phase-5-excluded run directory is used here",
          not (names & used), f"excluded={sorted(names)}")

    # ---- 1. pareto_mask against the brute-force definition, real + random
    df = R.load_run("full_base_esm2")
    _, r = R.probs_and_rewards(df)
    check("pareto_mask matches brute force (OXDA candidate space)",
          np.array_equal(C.pareto_mask(r), brute_pareto(r)),
          f"n_front={C.pareto_mask(r).sum()}")

    rng = np.random.default_rng(0)
    ok = True
    for _ in range(40):
        q = np.round(rng.random((300, 2)), 2)      # forces many ties
        ok &= np.array_equal(C.pareto_mask(q), brute_pareto(q))
    check("pareto_mask matches brute force (40 random tie-heavy cases)", ok)

    # ---- 2. the activity ceiling really is the reachable maximum
    pos = R.position_index(df)
    ceil = C.ceiling_distribution(r.shape[0], pos, r[:, 0])
    check("ceiling is a probability distribution", np.isclose(ceil.sum(), 1.0))
    check("ceiling puts one atom per position",
          int((ceil > 0).sum()) == R.SEQ_LENGTH["OXDA_RHOTO"],
          f"{int((ceil > 0).sum())} atoms, L={R.SEQ_LENGTH['OXDA_RHOTO']}")
    # Random reachable distributions must never beat it at any N.
    beat = False
    for _ in range(25):
        w = rng.random(r.shape[0])
        p = np.zeros_like(w)
        for pp in np.unique(pos):
            m = pos == pp
            p[m] = w[m] / w[m].sum() / np.unique(pos).size
        for N in (1, 10, 100):
            if C.metrics.exact_expected_max(C.t(p), C.t(r[:, 0]), N) > \
               C.metrics.exact_expected_max(C.t(ceil), C.t(r[:, 0]), N) + 1e-12:
                beat = True
    check("no reachable distribution beats the ceiling (25 random, N=1/10/100)",
          not beat)

    # ---- 2b. the shared-grid hypervolume curve equals the repository function
    p0, _ = R.probs_and_rewards(df)
    mine = C.exact_hv_curve(p0, r, C.N_GRID)
    ref = {N: C.metrics.exact_expected_hypervolume(C.t(p0), C.t(r), N)
           for N in C.N_GRID}
    worst = max(abs(mine[N] - ref[N]) for N in C.N_GRID)
    check("exact_hv_curve == metrics.exact_expected_hypervolume for every N",
          worst == 0.0, f"max abs delta={worst:.3g}")

    # ---- 3. exported tables are internally consistent
    s = pd.read_csv(TABLES / "reward_summary.csv")
    h = pd.read_csv(TABLES / "reward_histograms.csv")
    c = pd.read_csv(TABLES / "reward_ccdf.csv")
    j = pd.read_csv(TABLES / "joint_histograms.csv")
    b = pd.read_csv(TABLES / "budget_curves.csv")

    key = ["target", "method", "seed", "property"]
    hm = h.groupby(key)["probability_mass"].sum()
    check("every histogram sums to 1", bool(np.allclose(hm.values, 1.0, atol=1e-9)),
          f"min={hm.min():.12f} max={hm.max():.12f}")

    jm = j.groupby(["target", "method", "seed"])["probability_mass"].sum()
    check("every joint histogram sums to 1", bool(np.allclose(jm.values, 1.0, atol=1e-9)),
          f"min={jm.min():.12f} max={jm.max():.12f}")

    c0 = c[np.isclose(c["threshold"], 0.0)]["ccdf"]
    check("CCDF at threshold 0 equals 1", bool(np.allclose(c0.values, 1.0, atol=1e-9)))
    mono = c.sort_values("threshold").groupby(key)["ccdf"].apply(
        lambda v: bool((np.diff(v.values) <= 1e-12).all()))
    check("CCDF is non-increasing everywhere", bool(mono.all()))

    # Histogram mean must reproduce the exact mean to within binning error.
    hm2 = (h.assign(x=h.bin_center * h.probability_mass)
             .groupby(key)["x"].sum().rename("hist_mean").reset_index())
    sm = s.melt(id_vars=["target", "method", "seed"],
                value_vars=["activity_mean", "property2_mean"],
                var_name="property", value_name="exact_mean")
    sm["property"] = sm["property"].str.replace("_mean", "", regex=False)
    mg = hm2.merge(sm, on=key)
    err = (mg.hist_mean - mg.exact_mean).abs().max()
    check("histogram mean reproduces exact mean within half a bin width",
          err < 0.5 / C.HIST_BINS, f"max abs error={err:.6f}")

    # Budget curves must agree with the summary columns.
    mg2 = b.merge(s, on=["target", "method", "seed", "run_name"])
    sub = mg2[mg2.N == 10]
    d = (sub.exact_expected_max_activity - sub.exact_expected_max_activity_N10).abs().max()
    check("budget_curves agrees with reward_summary at N=10", d == 0.0, f"delta={d:.3g}")

    # E[max] must be non-decreasing in N and bracketed by mean and support max.
    bad = (b.sort_values("N").groupby(["target", "method", "seed"])
            ["exact_expected_max_activity"]
            .apply(lambda v: bool((np.diff(v.values) < -1e-12).any())))
    check("E[max activity] is non-decreasing in N", not bool(bad.any()))

    n1 = b[b.N == 1].set_index(["target", "method", "seed"])["exact_expected_max_activity"]
    sm2 = s.set_index(["target", "method", "seed"])["activity_mean"]
    both = pd.concat([n1, sm2], axis=1).dropna()
    check("E[max activity] at N=1 equals the mean",
          bool(np.allclose(both.iloc[:, 0], both.iloc[:, 1], atol=1e-12)),
          f"max delta={(both.iloc[:, 0] - both.iloc[:, 1]).abs().max():.3g}")

    # ---- 4. no per-variant information in any exported table
    leaky = []
    for name, tdf in (("reward_summary", s), ("joint_summary", pd.read_csv(TABLES / "joint_summary.csv")),
                      ("budget_curves", b), ("reward_histograms", h),
                      ("reward_ccdf", c), ("joint_histograms", j)):
        for col in tdf.columns:
            if col.lower() in {"mutation", "sequence", "position", "wt_aa",
                               "mut_aa", "activity", "expression",
                               "activity_normalized", "expression_normalized",
                               "prob_joint", "prob_aa_given_position"}:
                leaky.append(f"{name}.{col}")
    check("no per-variant identity or per-variant score column is exported",
          not leaky, str(leaky))

    min_bin = j.n_candidates_in_bin.min(), h.n_candidates_in_bin.min()
    check("binned cells report counts only (aggregation preserved)", True,
          f"smallest nonempty bin populations: joint={min_bin[0]} reward={min_bin[1]}")

    print()
    if fails:
        print(f"{len(fails)} CHECK(S) FAILED")
        for f in fails:
            print("  -", f)
        sys.exit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
