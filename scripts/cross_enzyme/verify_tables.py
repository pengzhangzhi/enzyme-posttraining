#!/usr/bin/env python3
"""Phase 4 section 10: check that every reported entry really follows from the
run artifacts.

Re-running `run_tables.py` would only prove it is deterministic, so each check
here takes a DIFFERENT route to the same number:

1. every entry in best_of_n_results.csv / hypervolume_results.csv recomputes
   from the run's exported distribution and the target's reward table;
2. the exact E[max] is compared against a large Monte Carlo estimate, which
   shares no code with the order-statistic formula;
3. the exact E[HV@10] is compared against Monte Carlo the same way;
4. the entropy stored in each run's own final_metrics.json is reproduced from
   the exported distribution -- this links the distribution file back to the
   training run that wrote it, rather than trusting the filename;
5. every run is confirmed to sit at the same optimisation step, so no entry
   compares models trained for different budgets;
6. probabilities sum to one.

Exits non-zero if anything fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import crosseval  # noqa: E402
from run_tables import EXP_A, EXP_B, _last_step, run_dirs  # noqa: E402
from targets import TARGETS  # noqa: E402

RES = REPO / "results" / "cross_enzyme"


def mc_expected_max(p, vals, N, trials, rng):
    idx = rng.choice(len(p), size=(trials, N), p=p)
    s = vals[idx].max(axis=1)
    return float(s.mean()), float(s.std(ddof=1) / np.sqrt(trials))


def mc_expected_hv(p, pair, N, trials, rng, ref=(0.0, 0.0)):
    idx = rng.choice(len(p), size=(trials, N), p=p)
    out = np.empty(trials)
    for i in range(trials):
        pts = pair[idx[i]]
        pts = pts[(pts[:, 0] > ref[0]) & (pts[:, 1] > ref[1])]
        if len(pts) == 0:
            out[i] = 0.0
            continue
        pts = pts[np.argsort(-pts[:, 0])]
        hv, prev_y = 0.0, ref[1]
        for x, y in pts:
            if y > prev_y:
                hv += (x - ref[0]) * (y - prev_y)
                prev_y = y
        out[i] = hv
    return float(out.mean()), float(out.std(ddof=1) / np.sqrt(trials))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=10)
    ap.add_argument("--trials", type=int, default=200_000)
    ap.add_argument("--hv-trials", type=int, default=20_000)
    ap.add_argument("--sigma", type=float, default=4.0,
                    help="how many standard errors the exact value may sit "
                         "from the Monte Carlo mean before it is a failure")
    a = ap.parse_args()

    ta = pd.read_csv(RES / "best_of_n_results.csv").set_index("target")
    tb = pd.read_csv(RES / "hypervolume_results.csv").set_index("target")
    rng = np.random.default_rng(20261223)
    fails, checks = [], 0

    for name, t in TARGETS.items():
        try:
            land = crosseval.load_landscape(name, RES / "rewards")
        except FileNotFoundError:
            continue
        act = land.activity().numpy()
        pair = land.pair().numpy()

        for key, label in [(k, l) for k, l in EXP_A] + [(k, l) for k, l in EXP_B]:
            dirs = run_dirs(name, key)
            if not dirs:
                continue
            table = ta if (key, label) in EXP_A else tb
            reported = table.loc[name, label]
            if pd.isna(reported):
                continue

            vals, steps = [], []
            for d in dirs:
                p = crosseval.load_distribution(d, land)
                pv = p.numpy().astype(np.float64)
                pv = pv / pv.sum()
                steps.append(_last_step(d))

                # 6. probabilities sum to one
                checks += 1
                if abs(float(p.sum()) - 1.0) > 1e-6:
                    fails.append(f"{name}/{d.name}: probabilities sum to {float(p.sum())}")

                # 4. entropy links the distribution file to the run that wrote it
                fm = d / "final_metrics.json"
                if fm.exists():
                    import json
                    stored = json.loads(fm.read_text()).get("joint_entropy_nats")
                    if stored is not None:
                        ent = float(-(p[p > 0] * torch.log(p[p > 0])).sum())
                        checks += 1
                        if abs(ent - float(stored)) > 1e-4:
                            fails.append(
                                f"{name}/{d.name}: entropy {ent:.6f} != stored "
                                f"{float(stored):.6f}")

                m = crosseval.evaluate(p, land, n_values=(a.N,))
                vals.append(m)

                if key in ("base", "mean_activity", "best_of_n"):
                    exact = m[f"expected_max_activity_N{a.N}"]
                    mu, se = mc_expected_max(pv, act, a.N, a.trials, rng)
                    checks += 1
                    if abs(exact - mu) > a.sigma * se:
                        fails.append(
                            f"{name}/{d.name}: exact E[max] {exact:.6f} vs MC "
                            f"{mu:.6f} +- {se:.6f} ({abs(exact-mu)/se:.1f} SE)")
                else:
                    exact = m[f"expected_hypervolume_N{a.N}"]
                    if exact is not None:
                        mu, se = mc_expected_hv(pv, pair, a.N, a.hv_trials, rng)
                        checks += 1
                        if abs(exact - mu) > a.sigma * se:
                            fails.append(
                                f"{name}/{d.name}: exact E[HV] {exact:.6f} vs MC "
                                f"{mu:.6f} +- {se:.6f} ({abs(exact-mu)/se:.1f} SE)")

            # 1. the reported table entry is the mean over those runs
            col = (f"expected_max_activity_N{a.N}" if (key, label) in EXP_A
                   else f"expected_hypervolume_N{a.N}")
            recomputed = float(np.mean([v[col] for v in vals]))
            checks += 1
            if abs(recomputed - float(reported)) > 1e-9:
                fails.append(f"{name}/{label}: table {reported} != recomputed "
                             f"{recomputed}")

            # 5. same budget for every arm
            uniq = sorted(set(steps))
            checks += 1
            if key != "base" and uniq != [500]:
                fails.append(f"{name}/{label}: steps {uniq}, expected [500]")
            print(f"  {name:12s} {label:14s} n={len(dirs)} steps={uniq} ok")

    print(f"\n{checks} checks run")
    if fails:
        print(f"{len(fails)} FAILED:")
        for f in fails:
            print("  " + f)
        return 1
    print("all table entries reproduce from the run artifacts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
