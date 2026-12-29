"""Aggregate the Worst-of-10 training logs for the six target panels."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
targets = ("OXDA_RHOTO", "CP2C9_HUMAN", "HXK4_HUMAN",
           "PTEN_HUMAN", "VKOR1_HUMAN", "SRC_HUMAN")
figure_dir = ROOT / "results/worst_of_n/figures"
records = []
for target in targets:
    for seed in (42, 43, 44):
        path = ROOT / f"results/h_{target}_seed{seed}/metrics.csv"
        frame = pd.read_csv(path)
        frame["target"] = target
        frame["seed"] = seed
        records.append(frame[["target", "seed", "step", "loss",
                              "eval/mean_activity_normalized"]])
data = pd.concat(records, ignore_index=True)
data.to_csv(figure_dir / "training_curves.csv", index=False)
fig, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
for axis, target in zip(axes.flat, targets):
    frame = data[data.target == target]
    for seed, run in frame.groupby("seed"):
        axis.plot(run.step, run["loss"], linewidth=.8, alpha=.65,
                  label=f"seed {seed}")
    axis.set(title=target, xlabel="Training step", ylabel="Weighted loss")
axes.flat[0].legend(fontsize=8)
for ext in ("pdf", "png"):
    fig.savefig(figure_dir / f"training_curves.{ext}", dpi=250)
