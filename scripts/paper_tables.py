#!/usr/bin/env python3
"""Export every results table as a machine-readable CSV, from the raw run data.

The tables in ``ABLATIONS.md`` and ``REPORT.md`` are hand-written prose. That is
fine for reading and bad for building a paper: a number copied into markdown has
no provenance and cannot be re-derived when a run is added or a comparison is
re-pinned. This script regenerates all of them from ``results/<run>/metrics.csv``
and ``config.yaml``, so the CSVs -- not the markdown -- are the source of truth
for figures and LaTeX tables.

    ./env/bin/python scripts/paper_tables.py --step 500 --out results/paper

Two deliberate choices, both of which matter for correctness:

* Every value is pinned at a chosen step read from ``metrics.csv``, never taken
  from ``final_metrics.json``. Several runs were resumed to 2,000 steps, so
  reading final metrics across arms silently compares different budgets. That
  contamination has already produced one retraction in this project.
* Values are emitted raw, with no rounding, so downstream rounding is a
  formatting decision made once in the paper rather than baked in here.
"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from sweep_table import read, pick  # noqa: E402  (same pinning rule as the CLI table)

try:
    import yaml
except ImportError:                                      # pragma: no cover
    raise SystemExit("needs pyyaml: ./env/bin/python -m pip install pyyaml")

# Knobs copied from each run's config, so a table row carries its own provenance.
KNOBS = ["objective", "eta", "N", "M", "alpha", "reference_mode",
         "reference_update_interval", "weighting", "batch_size",
         "learning_rate", "num_steps", "seed", "predictions_csv",
         "predictor_fold", "model_name"]

# Headline objectives first; then the diagnostics the brief asked to track.
EVAL_N = [1, 2, 5, 10, 20, 50, 100]
METRICS = (
    [f"eval/expected_max_activity_N{n}" for n in EVAL_N]
    + [f"eval/expected_max_expression_N{n}" for n in EVAL_N]
    + [f"eval/exact_expected_hypervolume_N{n}" for n in EVAL_N]
    + [f"eval/expected_hypervolume_N{n}" for n in EVAL_N]
    + ["eval/mean_activity", "eval/mean_expression",
       "eval/joint_entropy_nats", "eval/mean_conditional_entropy_nats",
       "eval/effective_support_size", "eval/expected_unique_mutations_N10",
       "eval/expected_unique_mutations_N100",
       "loss", "grad_norm", "weight_mean", "weight_min", "weight_max",
       "marginal_reward_mean", "frac_zero_reward", "reward_std",
       "reward_std_normalized", "reward_mean_normalized",
       "reward_p90_normalized", "n_unique_sampled", "skipped"]
)
# NO fallback from exact HV to the Monte Carlo estimate. `sweep_table.py`
# substitutes MC when exact is absent, which is right for watching a live run
# and wrong here: `pick` returns the latest populated row at or before `step`,
# so a silent substitution can also silently change the budget. Worse, the two
# differ systematically (MC runs ~0.0005-0.0007 high on these distributions),
# and mixing them across a table is how the hypervolume headline came to be
# reported from MC while the selection tables used exact. Both columns are
# emitted side by side; a missing exact value stays blank.
FALLBACK = {}

BON = "eval/expected_max_activity_N10"
HV = "eval/exact_expected_hypervolume_N10"


def load(run: Path, step: int):
    """One pinned row for a run, or None if it has no metrics at all."""
    rows = read(run)
    cfg_f = run / "config.yaml"
    cfg = yaml.safe_load(cfg_f.read_text()) if cfg_f.exists() else {}
    out = {"run": run.name}
    out.update({k: cfg.get(k) for k in KNOBS})
    if rows is None:                 # eval-only runs (the base generator)
        fm = run / "final_metrics.json"
        if not fm.exists():
            return None
        flat = json.loads(fm.read_text())
        flat = flat.get("eval", flat)
        out["pinned_step"] = 0
        for m in METRICS:
            v = flat.get(m, flat.get(m.split("/")[-1]))
            out[m] = v if v is not None else ""
        return out
    pinned = set()
    for m in METRICS:
        got = pick(rows, m, step)
        if got is None and m in FALLBACK:
            got = pick(rows, FALLBACK[m], step)
        if got is not None and got[0] != step:
            # Pinned somewhere other than the requested step: record it rather
            # than passing it off as the step-`step` value.
            out.setdefault("_offstep", []).append(f"{m}@{got[0]}")
        if got is None:
            out[m] = ""
        else:
            out[m] = got[1]
            pinned.add(got[0])
    out["pinned_step"] = max(pinned) if pinned else ""
    off = out.pop("_offstep", [])
    out["offstep_metrics"] = " ".join(off)
    return out


def write_csv(path: Path, rows, fields=None):
    if not rows:
        print(f"  (skipped {path.name}: no rows)")
        return
    fields = fields or list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {path.relative_to(ROOT)}  ({len(rows)} rows)")


def num(row, key):
    v = row.get(key, "")
    return float(v) if v not in ("", None) else None


def seed_group(master, names, label, metric):
    """Mean/std over seed replicates of one configuration."""
    vals = [(n, num(master[n], metric)) for n in names if n in master]
    vals = [(n, v) for n, v in vals if v is not None]
    if not vals:
        return None
    xs = [v for _, v in vals]
    return {
        "config": label, "metric": metric, "n_seeds": len(xs),
        "mean": statistics.mean(xs),
        "std": statistics.stdev(xs) if len(xs) > 1 else "",
        **{f"seed_{i+1}": v for i, (_, v) in enumerate(vals)},
        "runs": " ".join(n for n, _ in vals),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, default=500,
                    help="pin every value at this step (matched budget)")
    ap.add_argument("--out", default="results/paper")
    a = ap.parse_args()
    out = Path(a.out) if Path(a.out).is_absolute() else ROOT / a.out
    res = ROOT / "results"
    step = a.step

    # ---- master table: every run, every metric, one pinned step -------------
    master = {}
    for d in sorted(res.iterdir()):
        if not d.is_dir() or d.name in ("figures", "paper", "graddiag"):
            continue
        row = load(d, step)
        if row is not None:
            master[d.name] = row
    print(f"loaded {len(master)} runs, pinned at step {step}")
    write_csv(out / f"master_runs_step{step}.csv", list(master.values()),
              ["run", "pinned_step", "offstep_metrics"] + KNOBS + METRICS)

    # ---- Phase 2 headline: three seeds per objective ------------------------
    rows = []
    for label, names, metric in [
        ("best_of_n eta=100", ["bon_eta100_seed42", "bon_eta100_seed43",
                               "bon_eta100_seed44"], BON),
        ("hypervolume eta=60", ["hv_eta60_seed42", "hv_eta60_seed43",
                                "hv_eta60_seed44"], HV),
    ]:
        g = seed_group(master, names, label, metric)
        if g:
            rows.append(g)
    write_csv(out / "table_phase2_three_seeds.csv", rows)

    # ---- Experiment 1: cross-budget matrix ---------------------------------
    arms = {1: "bon_N1_eta20", 5: "bon_N5_eta20", 10: "bon_N10_eta20",
            20: "bon_N20_eta20", 50: "bon_N50_eta20"}
    base = master.get("full_base_esm2")
    rows = []
    for ntr, name in list(arms.items()) + [("10_replicate", "bon_eta20")]:
        if name not in master:
            continue
        r = {"N_train": ntr, "run": name}
        for ne in EVAL_N:
            col = f"eval/expected_max_activity_N{ne}"
            v, b = num(master[name], col), (num(base, col) if base else None)
            r[f"abs_N{ne}"] = v if v is not None else ""
            r[f"delta_N{ne}"] = (v - b) if (v is not None and b is not None) else ""
        rows.append(r)
    if base:
        rows.append({"N_train": "base", "run": "full_base_esm2",
                     **{f"abs_N{n}": num(base, f"eval/expected_max_activity_N{n}")
                        for n in EVAL_N}})
    write_csv(out / "table_exp1_budget_matrix.csv", rows)

    # ---- Experiment 2: reference strategies, paired across seeds -----------
    rows = []
    for metric in [HV, "eval/mean_activity", "eval/mean_expression",
                   "eval/joint_entropy_nats"]:
        on = [num(master[n], metric) for n in
              ["hv_ref_onpolicy", "hv_ref_onpolicy_seed43", "hv_ref_onpolicy_seed44"]
              if n in master]
        fx = [num(master[n], metric) for n in
              ["hv_ref_fixed", "hv_ref_fixed_seed43", "hv_ref_fixed_seed44"]
              if n in master]
        pairs = [(o, f) for o, f in zip(on, fx) if o is not None and f is not None]
        if not pairs:
            continue
        diffs = [o - f for o, f in pairs]
        rows.append({
            "metric": metric, "n_pairs": len(diffs),
            "onpolicy_mean": statistics.mean([o for o, _ in pairs]),
            "fixed_mean": statistics.mean([f for _, f in pairs]),
            "paired_diff_mean": statistics.mean(diffs),
            "paired_diff_std": statistics.stdev(diffs) if len(diffs) > 1 else "",
            "onpolicy_higher_in": sum(d > 0 for d in diffs),
        })
    write_csv(out / "table_exp2_reference_paired.csv", rows)
    write_csv(out / "table_exp2_reference_arms.csv",
              [master[n] for n in ["hv_ref_onpolicy", "hv_ref_periodic25",
                                   "hv_ref_periodic100", "hv_ref_fixed"]
               if n in master],
              ["run", "pinned_step", "reference_mode",
               "reference_update_interval", "eta", HV,
               "eval/expected_hypervolume_N10", "eval/mean_activity", "eval/mean_expression",
               "eval/joint_entropy_nats"])

    # ---- Experiment 4 downstream, Experiment 5, scalarization --------------
    for fname, names, extra in [
        ("table_exp4_downstream_M.csv",
         ["bon_M1_eta60", "bon_M8_eta60", "bon_eta60", "bon_M128_eta60",
          "hv_M1_eta60", "hv_M8_eta60", "hv_eta60", "hv_M128_eta60"], ["M"]),
        ("table_exp5_weighting.csv",
         ["bon_eta20", "bon_wpure", "bon_wexp",
          "hv_eta60", "hv_wpure", "hv_wexp", "full_eta0_null"], ["weighting"]),
        ("table_scalarization_vs_hv.csv",
         ["full_scalarized", "scal_eta20", "scal_eta60", "scal_eta100",
          "full_hypervolume", "hv_eta20", "hv_eta60", "hv_eta100"], []),
        ("table_eta_sweep.csv",
         [f"bon_eta{e}" for e in (5, 10, 20, 40, 60, 100)]
         + [f"hv_eta{e}" for e in (5, 10, 20, 40, 60, 100)]
         + ["eta3_best_of_n", "eta3_hypervolume"], []),
        ("table_exp3_eta_confound.csv",
         ["full_base_esm2", "meanact_eta1", "meanact_eta20", "meanact_eta100",
          "eta3_best_of_n", "bon_eta20", "bon_eta100"], []),
    ]:
        write_csv(out / fname,
                  [master[n] for n in names if n in master],
                  ["run", "pinned_step", "objective", "eta"] + extra
                  + [BON, HV, "eval/expected_hypervolume_N10",
                     "eval/mean_activity", "eval/mean_expression",
                     "eval/joint_entropy_nats", "frac_zero_reward",
                     "weight_mean", "weight_max", "grad_norm", "skipped"])

    # ---- provenance --------------------------------------------------------
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                                    capture_output=True, text=True).stdout.strip())
    except Exception:
        sha, dirty = "", None
    (out / "provenance.json").write_text(json.dumps({
        "git_sha": sha, "working_tree_dirty": dirty,
        "pinned_step": step, "n_runs": len(master),
        "note": "Values pinned from metrics.csv, not final_metrics.json: "
                "several runs were resumed to 2000 steps, so final metrics "
                "would compare different budgets.",
        "units": "predictor units; a predictor gain is not a biological gain",
    }, indent=2) + "\n")
    print(f"  wrote {(out / 'provenance.json').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
