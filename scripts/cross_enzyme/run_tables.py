#!/usr/bin/env python3
"""Phase 4 Experiments A and B: per-target tables and cross-target aggregates.

Outputs, all under `results/cross_enzyme/`:

    best_of_n_results.csv      Experiment A: base / mean reward / best-of-N
    hypervolume_results.csv    Experiment B: base / scalarization / hypervolume
    aggregate_statistics.csv   ranks, wins/ties/losses, with and without OXDA
    provenance.json            commit, checksums, steps, seeds, exact flags

Aggregation rules, all forced by the brief and by what the numbers mean:

* **Enzymes are the independent unit.**  Ranks and win counts are over
  targets, never over seeds; several seeds of one target are one observation.
* **Raw scores are never averaged across targets.**  Different assays, no
  shared unit.  Aggregates are ranks and win/loss counts only.  A per-target
  delta against the base generator is reported because it is interpretable
  within a target, but it is not averaged across them either.
* **OXDA stays identifiable** as the development target, and every aggregate
  is reported twice, with and without it.
* **Nothing missing is invented.**  A target with no completed run for a
  method is reported as missing and excluded from that comparison, with the
  exclusion counted in the output.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import crosseval  # noqa: E402
from targets import TARGETS  # noqa: E402

# method key -> (column label, run-directory suffix)
EXP_A = [("base", "Base"), ("mean_activity", "Mean reward"), ("best_of_n", "Best-of-N")]
EXP_B = [("base", "Base"), ("scalarized", "Scalarization"), ("hypervolume", "Hypervolume")]

#: The development target's Phase 1-3 runs live under their own names.
OXDA_RUNS = {
    "base": "full_base_esm2",
    "mean_activity": "meanact_eta100",
    "best_of_n": "bon_eta100_seed42",
    "scalarized": "scal_eta100",
    "hypervolume": "hv_eta60_seed42",
}


def _last_step(d: Path) -> int | None:
    """Final optimisation step of a run, read from its own metrics.csv."""
    m = d / "metrics.csv"
    if not m.exists():
        return 0  # the pretrained baseline is evaluated without training
    lines = m.read_text().strip().splitlines()
    if len(lines) < 2:
        return None
    try:
        return int(lines[-1].split(",")[0])
    except ValueError:
        return None


def run_dirs(target: str, method: str) -> list[Path]:
    """Every completed run directory for one (target, method), seeds included."""
    res = REPO / "results"
    if target == "OXDA_RHOTO":
        base = OXDA_RUNS[method]
        stem = base.replace("_seed42", "")
        cands = [res / base] + sorted(res.glob(f"{stem}_seed*"))
    else:
        cands = [res / f"ce_{target}_{method}"] + sorted(
            res.glob(f"ce_{target}_{method}_seed*"))
    out, seen = [], set()
    for d in cands:
        if d.name in seen or not d.is_dir():
            continue
        if not (d / "mutation_distribution.csv").exists():
            continue
        seen.add(d.name)
        out.append(d)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--rewards-dir", default="results/cross_enzyme/rewards")
    ap.add_argument("--out-dir", default="results/cross_enzyme")
    a = ap.parse_args()

    rewards_dir = REPO / a.rewards_dir
    out_dir = REPO / a.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, missing, prov_runs = [], [], []
    for name in TARGETS:
        try:
            land = crosseval.load_landscape(name, rewards_dir)
        except FileNotFoundError as e:
            missing.append({"target": name, "method": "*", "reason": str(e)})
            print(f"{name}: no reward table -- every method unavailable")
            continue
        for method in ("base", "mean_activity", "best_of_n",
                       "scalarized", "hypervolume"):
            dirs = run_dirs(name, method)
            if not dirs:
                missing.append({"target": name, "method": method,
                                "reason": "no completed run with an exported distribution"})
                continue
            vals = []
            for d in dirs:
                p = crosseval.load_distribution(d, land)
                m = crosseval.evaluate(p, land, n_values=(a.N,))
                m["run"] = d.name
                vals.append(m)
                prov_runs.append({
                    "target": name, "method": method, "run": d.name,
                    "last_step": _last_step(d),
                    "best_of_n_is_exact": bool(m["best_of_n_is_exact"]),
                    "hypervolume_is_exact": m.get("hypervolume_is_exact"),
                })
            s = pd.DataFrame(vals)
            rec = {
                "target": name,
                "development_dataset": int(TARGETS[name].development),
                "method": method,
                "n_seeds": len(dirs),
                "runs": ";".join(d.name for d in dirs),
                "activity_property": TARGETS[name].labels[TARGETS[name].activity_index],
                f"bon{a.N}_mean": s[f"expected_max_activity_N{a.N}"].mean(),
                f"bon{a.N}_std": s[f"expected_max_activity_N{a.N}"].std(ddof=1) if len(s) > 1 else None,
                f"bon{a.N}_raw_mean": s[f"expected_max_activity_raw_N{a.N}"].mean(),
                "best_of_n_is_exact": bool(s["best_of_n_is_exact"].all()),
            }
            if f"expected_hypervolume_N{a.N}" in s.columns and s[f"expected_hypervolume_N{a.N}"].notna().all():
                rec[f"hv{a.N}_mean"] = s[f"expected_hypervolume_N{a.N}"].mean()
                rec[f"hv{a.N}_std"] = (s[f"expected_hypervolume_N{a.N}"].std(ddof=1)
                                       if len(s) > 1 else None)
                rec["hypervolume_is_exact"] = bool(s["hypervolume_is_exact"].all())
            else:
                rec[f"hv{a.N}_mean"] = None
                rec[f"hv{a.N}_std"] = None
                rec["hypervolume_is_exact"] = None
            rec["mean_activity_norm"] = s["mean_activity"].mean()
            rec["joint_entropy_nats"] = s["joint_entropy_nats"].mean()
            rows.append(rec)
            print(f"{name:12s} {method:14s} n={len(dirs)} "
                  f"bo{a.N}={rec[f'bon{a.N}_mean']:.5f} "
                  f"hv{a.N}=" + (f"{rec[f'hv{a.N}_mean']:.5f}"
                                 if rec[f"hv{a.N}_mean"] is not None else "n/a"))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "method_metrics.csv", index=False)

    def table(methods, metric, fname):
        """One row per target, one column per method, plus rank and wins."""
        keys = [m for m, _ in methods]
        recs = []
        for name in TARGETS:
            sub = df[df["target"] == name]
            rec = {"target": name,
                   "development_dataset": int(TARGETS[name].development)}
            present = {}
            for key, label in methods:
                r = sub[sub["method"] == key]
                v = None if r.empty else r.iloc[0][metric]
                if v is not None and pd.notna(v):
                    present[key] = float(v)
                    sd = r.iloc[0].get(metric.replace("_mean", "_std"))
                    rec[label] = float(v)
                    rec[f"{label} sd"] = (float(sd) if sd is not None
                                          and pd.notna(sd) else None)
                    rec[f"{label} n"] = int(r.iloc[0]["n_seeds"])
                else:
                    rec[label] = None
                    rec[f"{label} sd"] = None
                    rec[f"{label} n"] = 0
            if len(present) == len(keys):
                order = sorted(present, key=lambda k: -present[k])
                for i, k in enumerate(order):
                    rec[f"rank_{dict(methods)[k]}"] = i + 1
                rec["complete"] = 1
                rec["winner"] = dict(methods)[order[0]]
            else:
                rec["complete"] = 0
                rec["winner"] = None
            recs.append(rec)
        t = pd.DataFrame(recs)
        t.to_csv(out_dir / fname, index=False)
        return t

    ta = table(EXP_A, f"bon{a.N}_mean", "best_of_n_results.csv")
    tb = table(EXP_B, f"hv{a.N}_mean", "hypervolume_results.csv")

    # ---- aggregates: ranks and wins over TARGETS, with and without OXDA
    agg = []
    for exp, t, methods in (("A_best_of_n", ta, EXP_A), ("B_hypervolume", tb, EXP_B)):
        # "all", "excluding the development target", and -- because the brief
        # asks how sensitive the conclusion is to any one enzyme -- every
        # leave-one-target-out subset.
        scopes = [("all_targets", t),
                  ("excluding_OXDA", t[t["development_dataset"] == 0])]
        for name in t["target"]:
            scopes.append((f"leave_out_{name}", t[t["target"] != name]))
        for scope, sel in scopes:
            comp = sel[sel["complete"] == 1]
            for key, label in methods:
                col = f"rank_{label}"
                if comp.empty or col not in comp:
                    agg.append({"experiment": exp, "scope": scope, "method": label,
                                "n_targets_complete": 0, "mean_rank": None,
                                "wins": None, "losses": None})
                    continue
                agg.append({
                    "experiment": exp, "scope": scope, "method": label,
                    "n_targets_complete": int(len(comp)),
                    "mean_rank": round(float(comp[col].mean()), 3),
                    "wins": int((comp["winner"] == label).sum()),
                    "losses": int((comp["winner"] != label).sum()),
                })
    pd.DataFrame(agg).to_csv(out_dir / "aggregate_statistics.csv", index=False)

    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    prov = {
        "commit": commit,
        "N": a.N,
        "metric_definitions": {
            "best_of_n": "exact E[max activity over N iid draws], "
                         "metrics.exact_expected_max on the normalized activity",
            "hypervolume": "exact E[HV@N] over (activity, secondary) normalized, "
                           "metrics.exact_expected_hypervolume, reference (0,0)",
        },
        "normalization": "per-target fixed min-max over that target's complete "
                         "19L reward table; never shared across targets",
        "eta_policy": "transferred from the OXDA development target, not retuned",
        "reward_tables": {
            n: json.loads((rewards_dir / f"{n}_predictions_fold0.meta.json").read_text())
            if (rewards_dir / f"{n}_predictions_fold0.meta.json").exists()
            else (json.loads((REPO / "data" / "predictions_fold0.meta.json").read_text())
                  if n == "OXDA_RHOTO"
                  and (REPO / "data" / "predictions_fold0.meta.json").exists() else None)
            for n in TARGETS
        },
        "missing": missing,
        "runs": prov_runs,
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2, default=str))

    print("\n--- Experiment A: expected best-of-%d activity (normalized) ---" % a.N)
    cols = ["target"] + [l for _, l in EXP_A]
    print(ta[cols].to_string(index=False))
    print("\n--- Experiment B: exact expected hypervolume@%d ---" % a.N)
    cols = ["target"] + [l for _, l in EXP_B]
    print(tb[cols].to_string(index=False))
    if missing:
        print("\nMISSING (reported, not imputed):")
        for m in missing:
            print(f"  {m['target']:12s} {m['method']:14s} {m['reason']}")
    print(f"\nwrote {out_dir}/best_of_n_results.csv, hypervolume_results.csv, "
          "aggregate_statistics.csv, provenance.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
