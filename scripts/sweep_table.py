#!/usr/bin/env python3
"""Compare sweep runs on their own objective at a chosen step.

Reads ``results/<run>/metrics.csv`` rather than ``final_metrics.json`` so that
runs of different lengths can be compared at a matched budget, and so that a
still-running job can be inspected.

    ./env/bin/python scripts/sweep_table.py --metric bon --step 500 results/bon_eta*
    ./env/bin/python scripts/sweep_table.py --metric hv  --step 500 --all-steps results/hv_eta*

The selection metric is the exact expected best-of-10 activity (``bon``) or the
exact expected hypervolume of 10 draws (``hv``) -- never mean reward, which is
not what these objectives optimise.
"""
import argparse
import csv
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Selection metric first, then the diagnostics we track for every run.
METRIC = {
    "bon": "eval/expected_max_activity_N10",
    "hv": "eval/exact_expected_hypervolume_N10",
}
# exact HV is only written at the final step; fall back to the MC estimate for
# intermediate steps so mid-run comparisons are still possible.
FALLBACK = {"eval/exact_expected_hypervolume_N10": "eval/expected_hypervolume_N10"}

DIAG = ["eval/mean_activity", "eval/mean_expression", "eval/joint_entropy_nats",
        "weight_mean", "grad_norm", "loss"]


def read(run: Path):
    f = run / "metrics.csv"
    if not f.exists():
        return None
    with f.open() as fh:
        return list(csv.DictReader(fh))


def pick(rows, col, step):
    """Latest row at or before `step` that actually has `col` populated."""
    best = None
    for r in rows:
        if int(r["step"]) > step:
            continue
        v = r.get(col, "")
        if v not in ("", None):
            best = (int(r["step"]), float(v))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--metric", choices=sorted(METRIC), required=True)
    ap.add_argument("--step", type=int, default=500)
    ap.add_argument("--all-steps", action="store_true",
                    help="print the selection metric at every eval step instead")
    ap.add_argument("--markdown", action="store_true",
                    help="emit a markdown table (for the report deliverables)")
    # Comma-separated, not nargs="+": a greedy list option silently swallows
    # the positional run paths that follow it, turning `--knobs eta
    # results/foo` into "the following arguments are required: runs".
    ap.add_argument("--knobs", default="eta,learning_rate,batch_size,M,N",
                    type=lambda v: [k for k in v.split(",") if k],
                    help="comma-separated hyperparameters to show, read from "
                         "each run config.yaml (e.g. --knobs eta,learning_rate)")
    a = ap.parse_args()

    col = METRIC[a.metric]
    runs = [Path(r) for r in a.runs]

    if a.all_steps:
        for run in runs:
            rows = read(run) or []
            pts = [(int(r["step"]), float(r[col])) for r in rows
                   if r.get(col) not in ("", None)]
            if not pts:
                alt = FALLBACK.get(col)
                pts = [(int(r["step"]), float(r[alt])) for r in rows
                       if alt and r.get(alt) not in ("", None)]
            print(f"\n{run.name}")
            for s, v in pts:
                print(f"  {s:5d}  {v:.5f}")
        return

    knob_hdr = list(a.knobs)
    hdr = (["run"] + knob_hdr + ["step", col.split('/')[-1]]
           + [d.split('/')[-1] for d in DIAG])
    rows_out, marks = [], []
    for run in runs:
        knobs = []
        if knob_hdr:
            cp = run / "config.yaml"
            cfg = {}
            if cp.exists():
                import yaml
                cfg = yaml.safe_load(cp.read_text()) or {}
            for k in knob_hdr:
                v = cfg.get(k, "")
                knobs.append(f"{v:g}" if isinstance(v, float) else str(v))
        rows = read(run)
        if not rows:
            rows_out.append([run.name] + knobs + ["-", "no metrics.csv"]
                            + [""] * len(DIAG))
            continue
        got, src = pick(rows, col, a.step), "exact"
        if got is None and col in FALLBACK:
            got, src = pick(rows, FALLBACK[col], a.step), "mc"
        if got is None:
            rows_out.append([run.name] + knobs + ["-", "n/a"] + [""] * len(DIAG))
            continue
        step, val = got
        marks.append(src)
        diag = []
        for d in DIAG:
            g = pick(rows, d, a.step)
            diag.append(f"{g[1]:.4f}" if g else "")
        rows_out.append([run.name] + knobs + [str(step), f"{val:.5f}"] + diag)

    mcol = 1 + len(knob_hdr) + 1       # index of the selection metric
    rows_out.sort(key=lambda r: -float(r[mcol]) if _num(r[mcol]) else math.inf)
    if a.markdown:
        print("| " + " | ".join(hdr) + " |")
        print("|" + "|".join("---" for _ in hdr) + "|")
        for r in rows_out:
            print("| " + " | ".join(str(x) for x in r) + " |")
    else:
        w = [max(len(str(x)) for x in [h] + [r[i] for r in rows_out])
             for i, h in enumerate(hdr)]
        print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
        print("  ".join("-" * w[i] for i in range(len(hdr))))
        for r in rows_out:
            print("  ".join(str(x).ljust(w[i]) for i, x in enumerate(r)))
    if "mc" in marks:
        print("\n# exact E[HV] is only written at the final step; intermediate steps "
              "fall back to the\n# Monte-Carlo estimate (hv_groups=2000, common random "
              "numbers).  The two agreed to\n# 2.8e-4 on the real landscape, but only "
              "final-step rows are exact.")


def _num(s):
    try:
        float(s); return True
    except ValueError:
        return False


if __name__ == "__main__":
    main()
