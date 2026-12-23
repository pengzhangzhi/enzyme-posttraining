#!/usr/bin/env python
"""Select eta for EVERY objective on the same downstream metric, J_N@10.

Why this script exists
----------------------
The tuned family in `preference_eval.py` uses each objective at the eta chosen
during Phase 2 -- and Phase 2 chose eta on *that objective's own* eval metric
(E[best-of-10 activity] for best-of-n, E[HV@10] for hypervolume).  Selecting
the preference-averaged objective's eta on J_N@10 while the baselines were
tuned on something else would give the new objective an advantage that has
nothing to do with the objective itself.

This script removes that asymmetry: it reads J_N@10 for every available
(objective, eta) run and reports the best eta per objective *under the same
selection rule*.  The resulting "oracle-eta" comparison is the one that should
carry the headline claim; the Phase-2-eta comparison is reported alongside it
so the effect of the selection rule itself is visible.

The `eta = inf` rows are the pure-weighting arms (`w = minmax_norm(g)`, no
`+1`).  Adam is scale invariant, so `1 + eta * gn` tends to pure weighting as
eta grows: pure weighting is the far end of the same axis, not a separate
method, and belongs in the same selection.

Comparability
-------------
`mutation_distribution.csv` is exported at a run's FINAL step, and several
early eta runs were later resumed to 2000 steps.  Training length changes J_N
substantially, so a 2000-step run is NOT comparable to a 500-step one.  Runs
are therefore tagged with their final step and, by default, only step-500 runs
enter the selection.  Pass --allow-mixed-steps to see every run anyway (the
off-step rows stay flagged in the CSV).
"""
import argparse
import csv
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import metrics                                    # noqa: E402
from preference_eval import load_distribution     # noqa: E402

# (objective, display label) -> [(run dir, eta), ...]
GRID = {
    "best_of_n": ("Best-of-N activity", [
        ("full_best_of_n", 1.0), ("bon_eta5", 5.0), ("bon_eta10", 10.0),
        ("bon500_eta20", 20.0), ("bon_eta40", 40.0), ("bon500_eta60", 60.0),
        ("bon_eta100_seed42", 100.0), ("bon_wpure", float("inf")),
    ]),
    "hypervolume": ("Expected hypervolume", [
        ("full_hypervolume", 1.0), ("hv_eta5", 5.0), ("hv_eta10", 10.0),
        ("hv500_eta20", 20.0), ("hv_eta40", 40.0), ("hv_eta60_seed42", 60.0),
        ("hv500_eta100", 100.0), ("hv_wpure", float("inf")),
    ]),
    "scalarized": ("Equal-weight scalarization", [
        ("full_scalarized", 1.0), ("scal_eta20", 20.0),
        ("scal_eta60", 60.0), ("scal_eta100", 100.0),
    ]),
    "mean_activity": ("Mean activity", [
        ("full_eta0_null", 0.0), ("full_mean_activity", 1.0),
        ("meanact_eta20", 20.0), ("meanact_eta100", 100.0),
    ]),
    "preference_best_of_n": ("Preference-averaged best-of-N (ours)", [
        ("pref_eta5", 5.0), ("pref_eta20", 20.0), ("pref_eta60", 60.0),
        ("pref_eta100", 100.0), ("pref_eta200", 200.0),
        ("pref_eta400", 400.0), ("pref_eta800", 800.0),
    ]),
}


def final_step(run: str):
    p = ROOT / "results" / run / "metrics.csv"
    if not p.exists():
        return None
    lines = p.read_text().strip().splitlines()
    if len(lines) < 2:
        return None
    try:
        return int(lines[-1].split(",")[0])
    except ValueError:
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--n-alpha", type=int, default=101)
    ap.add_argument("--target-step", type=int, default=500,
                    help="Only runs whose final step equals this are eligible.")
    ap.add_argument("--allow-mixed-steps", action="store_true",
                    help="Let off-step runs win the selection (still flagged).")
    ap.add_argument("--out", default="results/preference/table_eta_selection_jn.csv")
    a = ap.parse_args()

    rows, best = [], {}
    for obj, (label, runs) in GRID.items():
        print(f"\n=== {label} ===")
        for run, eta in runs:
            dist = ROOT / "results" / run / "mutation_distribution.csv"
            if not dist.exists():
                print(f"  eta={eta:<6g} {run:<22} -- no exported distribution")
                continue
            p, r = load_distribution(ROOT / "results" / run)
            res = metrics.preference_averaged_best_of_n(
                p, r, N=a.N, n_alpha=a.n_alpha)
            j = res["preference_averaged_best_of_n"]
            st = final_step(run)
            on_step = (st == a.target_step)
            rows.append({
                "objective": obj, "label": label, "run": run, "eta": eta,
                "final_step": st if st is not None else "",
                "on_target_step": int(on_step),
                "J_N10": j,
                "worst_case_utility": res["worst_case_utility"],
                "worst_case_alpha": res["worst_case_alpha"],
            })
            flag = "" if on_step else f"   <-- step {st}, NOT comparable"
            print(f"  eta={eta:<6g} {run:<22} J_N@{a.N}={j:.5f}"
                  f"  worst={res['worst_case_utility']:.5f}{flag}")
            if on_step or a.allow_mixed_steps:
                if obj not in best or j > best[obj]["J_N10"]:
                    best[obj] = rows[-1]

    print(f"\n=== eta selected on J_N@{a.N} "
          f"(step {a.target_step} only{'; MIXED STEPS ALLOWED' if a.allow_mixed_steps else ''}) ===")
    for obj, b in sorted(best.items(), key=lambda kv: -kv[1]["J_N10"]):
        print(f"  {b['label']:38s} eta={b['eta']:<6g} J_N@{a.N}={b['J_N10']:.5f}  ({b['run']})")

    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) + ["selected"])
        w.writeheader()
        for row in rows:
            row = dict(row)
            row["selected"] = int(best.get(row["objective"], {}).get("run") == row["run"])
            w.writerow(row)
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
