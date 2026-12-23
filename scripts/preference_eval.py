#!/usr/bin/env python3
"""Experiment C: evaluate saved candidate distributions under unknown preferences.

Purely retrospective. It reads each run's exported
``results/<run>/mutation_distribution.csv`` -- which *is* that generator's exact
categorical law over all 6,916 single mutants, together with the predictor
scores on the fixed table-wide normalisation -- and computes the
preference-performance curve without touching a model. No GPU, no retraining,
nothing written back into any existing run directory.

    ./env/bin/python scripts/preference_eval.py --N 10 --out results/preference

One fixed checkpoint per method is used for every downstream preference, which
is the point: the candidate distribution has to be committed before alpha is
revealed, so selecting a checkpoint per alpha would answer a different and much
easier question.
"""
import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import metrics  # noqa: E402  (needs the repo root on the path first)

# Method -> (run directory, display label, seed replicates for the band).
# Each entry names the single fixed checkpoint used across all preferences.
#
# Two families, because one comparison is not enough to be honest here.
#
# "matched" is the original four-objective study: every arm at eta = 1 and
# 1,000 steps, which is the apples-to-apples set the brief asks for and the
# only family in which all six methods exist.
#
# "tuned" is each objective at the eta its own sweep selected, all at 500
# steps. It exists because Experiment 3 established that eta = 1 barely trains
# *any* objective -- the dense symmetric mean-activity control gains +0.76 from
# eta 1 to 100 -- so a matched-eta=1 comparison risks ranking tuning rather
# than objectives. That exact confound already invalidated one conclusion in
# this project. Mean expression was never swept over eta, so the tuned family
# is deliberately incomplete and says so.
#
# Exported distributions reflect each run's FINAL step, so families are kept
# budget-matched internally and the 2,000-step runs are excluded from both.
def _arm(found: tuple[str, list[str]], label: str) -> tuple[str, str, list[str]]:
    """(run, label, replicates) for a family entry, from seed_runs()."""
    return found[0], label, found[1]


def seed_runs(base: str, step: int = 500) -> tuple[str, list[str]]:
    """All runs of `base` across seeds, as (first, replicates).

    A run launched without SEED writes to `<base>`; one launched with SEED=n
    writes to `<base>_seedn`.  Both spellings are collected here, so adding a
    seed is a matter of launching it -- no code change, and no way for a seed
    to sit on disk while silently missing from the average.

    Runs whose final step is not `step` are refused.  This is not a nicety:
    `hv_eta60` was later resumed to 2,000 steps while `hv_eta60_seed42..44`
    stayed at 500, and exported distributions reflect a run's FINAL step, so
    globbing without this check silently averaged a 2,000-step run into a
    500-step seed mean and raised that arm by +0.0009.
    """
    res = ROOT / "results"

    def usable(name: str) -> bool:
        d = res / name
        if not (d / "mutation_distribution.csv").exists():
            return False
        m = d / "metrics.csv"
        if not m.exists():
            return False
        lines = m.read_text().strip().splitlines()
        try:
            return len(lines) > 1 and int(lines[-1].split(",")[0]) == step
        except ValueError:
            return False

    found = []
    if usable(base):
        found.append(base)
    found += sorted((d.name for d in res.glob(f"{base}_seed*") if usable(d.name)),
                    key=lambda n: int(n.rsplit("seed", 1)[1]))
    if not found:
        return base, []
    return found[0], found[1:]


MATCHED = [
    ("base_esm2",       "full_base_esm2",       "Base ESM2 (untrained)",      []),
    ("mean_activity",   "full_mean_activity",   "Mean activity",
     ["full_mean_activity_seed43", "full_mean_activity_seed44"]),
    ("mean_expression", "full_mean_expression", "Mean expression",            []),
    ("scalarized",      "full_scalarized",      "Equal-weight scalarization", []),
    ("best_of_n",       "full_best_of_n",       "Best-of-N activity",
     ["full_best_of_n_seed43", "full_best_of_n_seed44"]),
    ("hypervolume",     "full_hypervolume",     "Expected hypervolume",       []),
    ("eta0_null",       "full_eta0_null",       "eta = 0 null control",       []),
]

TUNED = [
    ("base_esm2",      "full_base_esm2",   "Base ESM2 (untrained)",            []),
    ("mean_activity",  "meanact_eta100",   "Mean activity (eta=100)",
     ["meanact_eta100_seed43", "meanact_eta100_seed44"]),
    ("scalarized",     "scal_eta100",      "Equal-weight scalarization (eta=100)",
     ["scal_eta100_seed43", "scal_eta100_seed44"]),
    ("best_of_n",      "bon_eta100_seed42", "Best-of-N activity (eta=100)",
     ["bon_eta100_seed43", "bon_eta100_seed44"]),
    ("hypervolume",      *_arm(seed_runs("hv_eta60"), "Expected hypervolume (eta=60)")),
    ("preference_best_of_n",
     *_arm(seed_runs("pref_eta200"),
           "Preference-averaged best-of-N, ours (eta=200)")),
]

# A third family in which EVERY objective's eta is chosen by the same rule --
# the downstream metric J_N@10 -- rather than by each objective's own Phase 2
# metric.  See scripts/pref_eta_selection.py for why this is necessary: without
# it the proposed objective would be the only one tuned on the reported metric.
# Populated from that script's selection; all arms are 500-step runs.
ORACLE_ETA = [
    ("base_esm2",      "full_base_esm2",   "Base ESM2 (untrained)",            []),
    ("mean_activity",  "meanact_eta100",   "Mean activity (eta=100)",
     ["meanact_eta100_seed43", "meanact_eta100_seed44"]),
    ("scalarized",     "scal_eta100",      "Equal-weight scalarization (eta=100)",
     ["scal_eta100_seed43", "scal_eta100_seed44"]),
    ("best_of_n",        *_arm(seed_runs("bon_wpure"),
                             "Best-of-N activity (pure weighting)")),
    ("hypervolume",      *_arm(seed_runs("hv_eta60"), "Expected hypervolume (eta=60)")),
    ("preference_best_of_n",
     *_arm(seed_runs("pref_eta200"),
           "Preference-averaged best-of-N, ours (eta=200)")),
]

FAMILIES = {"matched": MATCHED, "tuned": TUNED, "oracle_eta": ORACLE_ETA}

REPORT_ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]


def load_distribution(run: Path):
    """`(probs [K], rewards_normalized [K, 2])` from an exported distribution.

    Raises rather than defaulting if a column is missing: a silently absent
    predictor score would become a zero reward, which the project brief
    explicitly forbids.
    """
    f = run / "mutation_distribution.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} -- run evaluate.py --export-distribution")
    probs, act, expr = [], [], []
    with f.open() as fh:
        rd = csv.DictReader(fh)
        need = {"prob_joint", "activity_normalized", "expression_normalized"}
        missing = need - set(rd.fieldnames or [])
        if missing:
            raise KeyError(f"{f} is missing columns {sorted(missing)}")
        for row in rd:
            for col, dest in (("prob_joint", probs),
                              ("activity_normalized", act),
                              ("expression_normalized", expr)):
                v = row[col]
                if v in ("", None):
                    raise ValueError(
                        f"{f}: empty {col} for mutation {row.get('mutation')!r}; "
                        "refusing to treat a missing prediction as zero")
                dest.append(float(v))
    p = torch.tensor(probs, dtype=torch.float64)
    total = float(p.sum())
    if not (0.99 < total < 1.01):
        raise ValueError(f"{f}: probabilities sum to {total}, not ~1")
    p = p / total
    r = torch.stack([torch.tensor(act, dtype=torch.float64),
                     torch.tensor(expr, dtype=torch.float64)], dim=1)
    return p, r


def evaluate(run: Path, N: int, n_alpha: int) -> dict:
    p, r = load_distribution(run)
    out = metrics.preference_averaged_best_of_n(p, r, N=N, n_alpha=n_alpha)
    alphas = torch.tensor(out["alphas"], dtype=torch.float64)
    curve = torch.tensor(out["curve"], dtype=torch.float64)
    # Values at the alphas the results table reports, read off the same grid.
    out["at"] = curve_readout(alphas, curve)["at"]
    out["run"] = run.name
    return out


def curve_readout(alphas: torch.Tensor, curve: torch.Tensor) -> dict:
    """Every table quantity derived from one curve.

    Used both for a single run and for the seed-averaged curve, so that a
    multi-seed row never mixes a single seed's per-alpha values with a
    seed-averaged headline.  J is a trapezoid integral and therefore linear in
    the curve, so J(mean curve) == mean of per-seed J exactly; the caller
    asserts this.
    """
    at = {}
    for a in REPORT_ALPHAS:
        i = int(torch.argmin((alphas - a).abs()))
        assert abs(float(alphas[i]) - a) < 1e-9, (a, float(alphas[i]))
        at[f"alpha_{a:g}"] = float(curve[i])
    w = int(torch.argmin(curve))
    return {"at": at,
            "J": float(torch.trapezoid(curve, alphas)),
            "worst_case_utility": float(curve[w]),
            "worst_case_alpha": float(alphas[w]),
            "curve_range": float(curve.max() - curve.min())}


def complementarity(probs, rewards_normalized, N: int, n_alpha: int) -> dict:
    """How much the pool gains from choosing a *different* candidate per alpha.

    Both terms average over the same pools of `N` draws:

        J_N      = E_pool E_alpha[ max_i s_alpha(x_i) ]   choose per preference
        commit   = E_pool[ max_i (0.5 R1 + 0.5 R2)(x_i) ] one candidate for all

    `commit` is exactly `exact_expected_max` on the equal-weight scalarisation,
    because committing before alpha is revealed is optimally done on the mean
    of s_alpha under uniform alpha. The gap is the option value of diversity;
    `J_N - V_1` is for contrast the value of having any selection at all.
    """
    j = metrics.preference_averaged_best_of_n(
        probs, rewards_normalized, N=N, n_alpha=n_alpha)
    r = rewards_normalized.double().reshape(-1, 2)
    equal = 0.5 * r[:, 0] + 0.5 * r[:, 1]
    commit = metrics.exact_expected_max(probs, equal, N)
    v1 = metrics.preference_averaged_best_of_n(
        probs, rewards_normalized, N=1, n_alpha=n_alpha)
    out = {"J_N": j["preference_averaged_best_of_n"],
           "commit_to_one": commit,
           "option_value": j["preference_averaged_best_of_n"] - commit,
           "V_1": v1["preference_averaged_best_of_n"],
           "selection_value": j["preference_averaged_best_of_n"]
                              - v1["preference_averaged_best_of_n"]}
    # J_N >= commit >= V_1 must hold; the first is E[max] >= max E, the second
    # is monotonicity in N. A violation means the estimator is wrong.
    assert out["option_value"] >= -1e-12, out
    assert commit - out["V_1"] >= -1e-12, out
    return out


# Sensitivity analysis beyond the specified objective. The experiment defines
# J_N under alpha ~ Uniform(0,1); these re-weightings ask whether the ranking
# depends on that choice. They are a pure re-weighting of curves already
# computed -- no model, no extra evaluation.
PRIORS = {
    "uniform":          (1.0, 1.0),   # the specified objective
    "centred":          (5.0, 5.0),   # users mostly want a balance
    "expression_leaning": (2.0, 5.0),
    "activity_leaning": (5.0, 2.0),
    "polarised":        (0.5, 0.5),   # users mostly want one property or other
}


def beta_weights(alphas: torch.Tensor, a: float, b: float) -> torch.Tensor:
    """Unnormalised Beta(a, b) density on the preference grid.

    Beta(0.5, 0.5) diverges at the endpoints, so the density is evaluated on
    the open interval and the endpoints are clipped inward by half a grid step.
    The weights are renormalised by their own trapezoid integral, which makes
    the result a proper weighted average regardless of the clipping.
    """
    x = alphas.clone()
    if alphas.numel() > 1:
        h = float(alphas[1] - alphas[0])
        x = x.clamp(min=h / 2, max=1.0 - h / 2)
    return x.pow(a - 1.0) * (1.0 - x).pow(b - 1.0)


def prior_weighted_J(alphas: torch.Tensor, curve: torch.Tensor,
                     a: float, b: float) -> float:
    w = beta_weights(alphas, a, b)
    return float(torch.trapezoid(w * curve, alphas)
                 / torch.trapezoid(w, alphas))


def run_family(name, spec, N, n_alpha, n_budgets):
    print(f"\n=== family: {name} ===")
    methods, rows = [], []
    for key, run_name, label, seeds in spec:
        run = ROOT / "results" / run_name
        if not (run / "mutation_distribution.csv").exists():
            print(f"  !! {label}: no exported distribution, skipping")
            continue
        main_eval = evaluate(run, N, n_alpha)
        reps = [evaluate(ROOT / "results" / s, N, n_alpha) for s in seeds
                if (ROOT / "results" / s / "mutation_distribution.csv").exists()]
        entry = {"key": key, "label": label, "run": run_name,
                 "n_seeds": 1 + len(reps),
                 "seed_runs": [run_name] + [r["run"] for r in reps],
                 **{k: v for k, v in main_eval.items() if k != "run"}}
        js = [main_eval["preference_averaged_best_of_n"]] + \
             [r["preference_averaged_best_of_n"] for r in reps]
        entry["j_mean"] = statistics.mean(js)
        entry["j_std"] = statistics.stdev(js) if len(js) > 1 else None
        if reps:
            entry["seed_curves"] = [main_eval["curve"]] + [r["curve"] for r in reps]
        methods.append(entry)

        # Report every column off the SAME curve: the seed average when there
        # are replicates, the single run otherwise.  Mixing a single seed's
        # per-alpha values with a seed-averaged J produced rows whose columns
        # did not come from one object.
        alphas_t = torch.tensor(main_eval["alphas"], dtype=torch.float64)
        mean_curve = torch.tensor(entry.get("seed_curves") or [main_eval["curve"]],
                                  dtype=torch.float64).mean(0)
        ro = curve_readout(alphas_t, mean_curve)
        assert abs(ro["J"] - entry["j_mean"]) < 1e-9, (ro["J"], entry["j_mean"])
        entry["mean_curve"] = mean_curve.tolist()
        entry["readout"] = ro
        rows.append({"family": name, "method": label, "run": run_name,
                     "n_seeds": entry["n_seeds"], **ro["at"],
                     "average_J": ro["J"],
                     "J_mean_over_seeds": entry["j_mean"],
                     "J_std_over_seeds": entry["j_std"] if entry["j_std"] is not None else "",
                     "worst_case_utility": ro["worst_case_utility"],
                     "worst_case_alpha": ro["worst_case_alpha"],
                     "curve_range": ro["curve_range"]})
        sd = f" +- {entry['j_std']:.5f}" if entry["j_std"] is not None else ""
        print(f"  {label:38s} J={entry['j_mean']:.5f}{sd:>12s}  "
              f"worst={ro['worst_case_utility']:.5f} "
              f"@a={ro['worst_case_alpha']:.2f}  "
              f"(n={entry['n_seeds']})")

        p_, r_ = load_distribution(run)
        entry["complementarity"] = complementarity(p_, r_, N, n_alpha)
        entry["budgets"] = {
            str(n): metrics.preference_averaged_best_of_n(
                p_, r_, N=n, n_alpha=n_alpha)["preference_averaged_best_of_n"]
            for n in n_budgets}
    return methods, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=10,
                    help="screening budget (primary: 10)")
    ap.add_argument("--n-alpha", type=int, default=101,
                    help="preference grid points on [0, 1] (default 0.00..1.00)")
    ap.add_argument("--n-budgets", type=int, nargs="*",
                    default=[1, 2, 5, 10, 20, 50, 100],
                    help="extra budgets for the monotonicity check")
    ap.add_argument("--families", nargs="*", default=["matched", "tuned", "oracle_eta"],
                    choices=sorted(FAMILIES))
    ap.add_argument("--out", default="results/preference")
    a = ap.parse_args()
    out_dir = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {"N": a.N, "n_alpha": a.n_alpha, "families": {}}
    all_rows = []
    for fam in a.families:
        methods, rows = run_family(fam, FAMILIES[fam], a.N, a.n_alpha, a.n_budgets)
        # Regret against the best method at each preference: how much a user
        # with preference alpha loses by having been given this pool instead
        # of the best available one. Mean and worst over alpha are different
        # claims and both are reported.
        if methods:
            al = torch.tensor(methods[0]["alphas"], dtype=torch.float64)
            cur = {m["label"]: torch.tensor(
                m.get("seed_curves") or [m["curve"]], dtype=torch.float64).mean(0)
                for m in methods}
            best = torch.stack(list(cur.values())).max(0).values
            for m in methods:
                reg = best - cur[m["label"]]
                i = int(torch.argmax(reg))
                m["regret"] = {"mean": float(reg.mean()),
                               "max": float(reg[i]),
                               "max_at_alpha": float(al[i])}
            for m in methods:
                cur_m = cur[m["label"]]
                m["priors"] = {k: prior_weighted_J(al, cur_m, *ab)
                               for k, ab in PRIORS.items()}
        payload["families"][fam] = {"methods": methods}
        all_rows += rows

    # Convergence of the integral on the real distributions, not just in tests.
    ref_run = ROOT / "results" / "full_hypervolume"
    if (ref_run / "mutation_distribution.csv").exists():
        p_, r_ = load_distribution(ref_run)
        fine = metrics.preference_averaged_best_of_n(
            p_, r_, N=a.N, n_alpha=10001)["preference_averaged_best_of_n"]
        payload["grid_convergence"] = {
            "reference_n_alpha": 10001, "reference_J": fine,
            "abs_error": {str(k): abs(metrics.preference_averaged_best_of_n(
                p_, r_, N=a.N, n_alpha=k)["preference_averaged_best_of_n"] - fine)
                for k in (11, 21, 51, 101, 201, 501)}}
        print("\ngrid convergence on full_hypervolume (|J(n) - J(10001)|):")
        for k, v in payload["grid_convergence"]["abs_error"].items():
            print(f"  n_alpha={k:>4s}  {v:.3e}")

    (out_dir / "preference_curves.json").write_text(
        json.dumps(payload, indent=2) + "\n")
    with (out_dir / "table_preference.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0]))
        w.writeheader(); w.writerows(all_rows)
    print(f"\nwrote {out_dir.relative_to(ROOT)}/preference_curves.json "
          f"and table_preference.csv")


if __name__ == "__main__":
    main()
