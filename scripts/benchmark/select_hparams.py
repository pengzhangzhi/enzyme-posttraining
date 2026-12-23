#!/usr/bin/env python
"""Select each algorithm's hyperparameters from the Phase 6 tuning sweep.

Protocol, fixed before the sweep ran:

* Tuning happens on **OXDA_RHOTO only**, the development target, with seeds
  **900 and 901**.  Those seeds appear in no reported number anywhere.
* Every algorithm gets **four configurations** -- two learning rates crossed
  with two values of its own scale knob.  Equal budget by construction.
* Selection is on **the trained objective's own exact downstream metric**,
  averaged over the two tuning seeds.  Never on a held-out experimental
  label, and never on a metric the run was not optimising.
* The `mean_activity` selection transfers to the single-property reported
  objectives (`mean_activity`, `best_of_n`); the `hypervolume` selection
  transfers to the two-property ones (`scalarized`, `hypervolume`).  Phase 2
  transferred eta the same way, so this keeps the convention.

Writes results/benchmark/tuned_hyperparameters.json and tuning_sweep.csv.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "benchmark"

# objective -> the eval key it is actually optimising.
#
# Every reported objective gets its own selection.  An earlier draft tuned only
# `mean_activity` and `hypervolume` and transferred those choices to
# `best_of_n` and `scalarized`, but there is no defensible grouping: by
# property count scalarized pairs with hypervolume, and by reward density
# (dense `g` vs the mostly-zero `g` of the set-level objectives) it pairs with
# mean_activity.  The two groupings disagree about which eta each objective
# should inherit, so the transfer was a judgement call standing between the
# data and the result.  Tuning all four removes it for ~10 GPU-hours.
#
# `exact_expected_hypervolume_N10`, not `expected_hypervolume_N10`: the latter
# is a 10,000-group Monte Carlo estimate, the former the closed-form value from
# the enumerated distribution.  Phase 5 mixed the two in places; Phase 6 uses
# the exact quantity everywhere it exists.
CRITERION = {
    "mean_activity": "mean_activity",
    "hypervolume": "exact_expected_hypervolume_N10",
    "best_of_n": "expected_max_activity_N10",
    "scalarized": "_scalarized",          # derived below; no such eval key
}
HP_KEYS = ("eta", "top_q", "adv_norm", "clip", "n_inner", "dpo_beta",
           "learning_rate")
PAT = re.compile(r"^tune_OXDA_RHOTO_(?P<obj>mean_activity|hypervolume|"
                 r"best_of_n|scalarized)_"
                 r"(?P<alg>affine_rwr|rejection|reinforce|grpo|dpo)_"
                 r"(?P<hp>.+)_seed(?P<seed>\d+)$")


def collect() -> pd.DataFrame:
    rows = []
    for d in sorted((REPO / "results").glob("tune_OXDA_RHOTO_*")):
        m = PAT.match(d.name)
        if not m:
            continue
        fm = d / "final_metrics.json"
        cf = d / "config.yaml"
        if not fm.exists():
            rows.append({**m.groupdict(), "run": d.name, "status": "incomplete"})
            continue
        import yaml
        cfg = yaml.safe_load(cf.read_text())
        j = json.loads(fm.read_text())
        rec = {**m.groupdict(), "run": d.name, "status": "complete"}
        rec["seed"] = int(rec["seed"])
        for k in HP_KEYS:
            rec[k] = cfg.get(k)
        for k, v in j["final"].items():
            if isinstance(v, (int, float)):
                rec[f"final_{k}"] = v
        # The scalarized objective has no single eval key: it is the
        # equal-weight mix of the two normalized property means, which is
        # exactly what `objectives.scalarized_reward` averages.
        if {"mean_activity_normalized", "mean_expression_normalized"} <= set(j["final"]):
            rec["final__scalarized"] = (
                0.5 * j["final"]["mean_activity_normalized"]
                + 0.5 * j["final"]["mean_expression_normalized"])
        for k, v in j["baseline_step0"].items():
            if isinstance(v, (int, float)):
                rec[f"base_{k}"] = v
        met = pd.read_csv(d / "metrics.csv")
        rec["wall_clock_s"] = float(met["wall_clock_s"].max())
        for c in ("reward_evals", "sampled_backwards", "reference_forwards"):
            if c in met:
                rec[f"total_{c}"] = float(met[c].fillna(0).sum())
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = collect()
    if df.empty:
        raise SystemExit("no tuning runs found under results/tune_OXDA_RHOTO_*")
    df.to_csv(OUT / "tuning_sweep.csv", index=False)
    done = df[df.status == "complete"].copy()
    missing = df[df.status != "complete"]
    if len(missing):
        print(f"WARNING: {len(missing)} tuning runs incomplete:")
        print("  " + "\n  ".join(missing.run.tolist()[:20]))

    selected: dict[str, dict] = {}
    detail = []
    for obj, sub in done.groupby("obj"):
        crit = f"final_{CRITERION[obj]}"
        if crit not in sub:
            raise SystemExit(f"criterion {crit} missing for objective {obj}")
        selected[obj] = {}
        for alg, s in sub.groupby("alg"):
            agg = (s.groupby("hp")
                     .agg(score=(crit, "mean"), sd=(crit, "std"),
                          n=(crit, "size"))
                     .sort_values("score", ascending=False))
            best = agg.index[0]
            hp_row = s[s.hp == best].iloc[0]
            # Only the knobs this algorithm's grid actually varied.
            keys = {"affine_rwr": ("eta", "learning_rate"),
                    "rejection": ("top_q", "learning_rate"),
                    "reinforce": ("adv_norm", "learning_rate"),
                    "grpo": ("clip", "n_inner", "learning_rate"),
                    "dpo": ("dpo_beta", "learning_rate")}[alg]
            selected[obj][alg] = {k: hp_row[k] for k in keys}
            for hp, r in agg.iterrows():
                detail.append({"objective": obj, "algorithm": alg,
                               "hyperparameters": hp, "criterion": CRITERION[obj],
                               "score_mean": r.score, "score_sd": r.sd,
                               "n_seeds": int(r.n), "selected": hp == best})
            print(f"{obj:14s} {alg:11s} -> {best}   "
                  f"({CRITERION[obj]}={agg.score.iloc[0]:.5f}; "
                  f"worst in grid {agg.score.iloc[-1]:.5f})")
    pd.DataFrame(detail).to_csv(OUT / "tuning_selection.csv", index=False)
    (OUT / "tuned_hyperparameters.json").write_text(json.dumps({
        "protocol": {
            "target": "OXDA_RHOTO (development target only)",
            "tuning_seeds": [900, 901],
            "evaluation_seeds": [42, 43, 44],
            "configurations_per_algorithm": 4,
            "grid_shape": "2 learning rates x 2 values of the algorithm's own knob",
            "criterion": CRITERION,
            "transfer": "none -- every reported objective is tuned directly",
            "notes": [
                "The learning rate is in every grid because the arms produce "
                "gradients of very different norm; comparing them at one fixed "
                "learning rate would leave the effective step size unmatched.",
                "affine_rwr is tuned on the same four-point grid as the other "
                "arms, but its eta was ALSO selected in Phase 2 over a "
                "six-point grid, so its total historical tuning budget is the "
                "largest of any arm.  Reported, not corrected for.",
                "grpo's n_inner is fixed at 2, not tuned: n_inner > 1 is what "
                "makes the clipped ratio active at all, and it costs n_inner x "
                "the gradient evaluations of the other arms at equal reward "
                "budget.",
            ],
        },
        "selected": selected,
    }, indent=2, default=str) + "\n")
    print(f"\nwrote {OUT/'tuned_hyperparameters.json'}")


if __name__ == "__main__":
    main()
