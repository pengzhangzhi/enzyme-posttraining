"""Evaluate all four Experiment H arms on the normalized activity scale."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/cross_enzyme"))
from crosseval import load_distribution, load_landscape
from metrics import exact_expected_max

source = ROOT / "results/cross_enzyme"
out = ROOT / "results/worst_of_n"
tables = out / "tables"
figures = out / "figures"
for directory in (tables, figures):
    directory.mkdir(parents=True, exist_ok=True)
rows, curves = [], []
rng = np.random.default_rng(814)
entries = [entry for entry in pd.read_csv(source / "method_metrics.csv").itertuples()
           if entry.method in ("base", "mean_activity", "best_of_n")]
from types import SimpleNamespace
for target in sorted({entry.target for entry in entries}):
    entries.append(SimpleNamespace(target=target, method="worst_of_n",
                                   runs=";".join(f"h_{target}_seed{seed}"
                                                 for seed in (42, 43, 44))))
for entry in entries:
    landscape = load_landscape(entry.target, source / "rewards")
    reward = landscape.activity()
    order = reward.numpy().argsort()
    for run in entry.runs.split(";"):
        directory = ROOT / "results" / run
        prob = load_distribution(directory, landscape)
        p = prob.numpy()[order]
        r = reward.numpy()[order]
        cdf = p.cumsum()
        entropy = -np.dot(p[p > 0], np.log(p[p > 0]))
        record = dict(target=entry.target, method=entry.method, run=run,
                      entropy=entropy, effective_support=np.exp(entropy),
                      mean=p @ r, best10=exact_expected_max(prob, reward, 10))
        for q in (1, 5, 10):
            record[f"q{q}"] = r[cdf.searchsorted(q / 100)]
        for n in (1, 2, 5, 10, 20, 50, 100):
            record[f"worst{n}"] = -exact_expected_max(prob, -reward, n)
        sample = rng.choice(r, (100000, 10), p=p).min(axis=1)
        record.update(mc10=sample.mean(), mc_se=sample.std(ddof=1)/np.sqrt(len(sample)))
        assert abs(record["mc10"] - record["worst10"]) < 5 * record["mc_se"]
        rows.append(record)
        for threshold in np.linspace(0, 1, 101):
            curves.append((entry.target, entry.method, run, threshold, p[r <= threshold].sum()))

df = pd.DataFrame(rows)
df.to_csv(tables / "raw_evaluation.csv", index=False)
keys = ["target", "method"]
summary = df.groupby(keys)[["worst10","mean","best10"]].agg(["mean","std"])
summary.to_csv(tables / "cross_objective.csv")
summary.to_latex(tables / "cross_objective.tex", float_format="%.3f", na_rep="—")
primary = summary["worst10"].unstack()
means = primary["mean"]
display = means.copy().astype(object)
for method in means:
    display[method] = [f"{m:.3f}" if np.isnan(s) else f"{m:.3f} ± {s:.3f}"
                       for m,s in zip(means[method], primary["std"][method])]
display = display.T
display["Avg. rank"] = means.rank(axis=1,ascending=False).mean().round(3)
display.to_csv(tables / "primary.csv")
display.to_latex(tables / "primary.tex")
rank_summary = pd.DataFrame({
    metric: summary[metric]["mean"].unstack().rank(axis=1, ascending=False).mean()
    for metric in ("worst10", "mean", "best10")
})
rank_summary.to_csv(tables / "average_ranks.csv")
cdf_data = pd.DataFrame(curves, columns=keys+["run","threshold","cdf"])
cdf_data.to_csv(figures / "reward_cdf.csv",index=False)
budgets = df.melt(id_vars=keys+["run"],value_vars=[f"worst{n}" for n in (1,2,5,10,20,50,100)],
                  var_name="budget",value_name="reward")
budgets.budget = budgets.budget.str.slice(5).astype(int)
budgets.to_csv(figures / "screening_budgets.csv",index=False)
for data,x,y,name in [(cdf_data,"threshold","cdf","cdf"),(budgets,"budget","reward","budgets")]:
    fig, axes = plt.subplots(2,3,figsize=(11,6),layout="constrained")
    for ax,(target,group) in zip(axes.flat,data.groupby("target")):
        for method, frame in group.groupby("method"):
            agg = frame.groupby(x)[y].agg(["mean","std"]).fillna(0)
            ax.plot(agg.index,agg["mean"],label=method)
            ax.fill_between(agg.index,agg["mean"]-agg["std"],agg["mean"]+agg["std"],alpha=.15)
        ax.set(title=target,xlabel="Evaluation budget" if x=="budget" else "Normalized reward",
               ylabel="Expected minimum" if x=="budget" else "Cumulative probability")
        if x=="budget":
            ax.set_xscale("log")
    axes.flat[0].legend(fontsize=8)
    for ext in ("pdf","png"):
        fig.savefig(figures / f"{'reward_cdf' if name == 'cdf' else 'screening_budgets'}.{ext}",dpi=250)
print(display.to_string())
print(rank_summary.to_string())
