"""Compute every table in `results/distribution_analysis/tables/`.

Reads only the enumerated `mutation_distribution.csv` of each registered run
(see `runs.py`).  No checkpoint is loaded, no model is run, nothing is sampled.

All distribution-level quantities are **exact**, computed in float64 over the
complete 19L candidate space with the learned probabilities as weights:

  * `E[max R]` over N draws       -- order-statistic sum (`metrics.exact_expected_max`)
  * `E[HV]` over N draws          -- 2-D survival grid (`metrics.exact_expected_hypervolume`)
  * quantiles, moments, CCDF      -- probability-weighted, never per-candidate-uniform

The only Monte Carlo numbers anywhere in this directory are the pre-existing
`expected_hypervolume_N*` keys in each run's `final_metrics.json`, which are
reported alongside the exact values purely as an agreement check.

Usage:  ./env/bin/python results/distribution_analysis/scripts/compute.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import metrics  # noqa: E402  (the repository's own exact estimators)
import runs as R  # noqa: E402

OUT = Path(__file__).resolve().parents[1]
TABLES = OUT / "tables"

# Screening budgets.  N=1 is the plain mean, which makes the budget curve a
# decomposition: the gain at N=1 is the mean shift, and anything above that is
# the tail.
N_GRID = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000]
PRIMARY_N = 10
EPS_FRONT = 0.05               # epsilon-relaxed Pareto front (normalised units)

HIST_BINS = 50                 # 1-D reward histograms, fixed on [0, 1]
JOINT_BINS = 40                # 2-D joint histograms, fixed on [0, 1]^2
CCDF_GRID = np.linspace(0.0, 1.0, 201)
QUANTILES = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 0.999]


# --------------------------------------------------------------- helpers

def t(x) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float64)


def weighted_moments(p: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    mean = float((p * v).sum())
    var = float((p * (v - mean) ** 2).sum())
    return mean, float(np.sqrt(max(var, 0.0)))


def weighted_quantile(p: np.ndarray, v: np.ndarray, q: float) -> float:
    order = np.argsort(v, kind="mergesort")
    vs, ps = v[order], p[order]
    cdf = np.cumsum(ps) / ps.sum()
    return float(vs[min(int(np.searchsorted(cdf, q)), vs.size - 1)])


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(p - q).sum())


def shannon_entropy(p: np.ndarray) -> float:
    nz = p[p > 0]
    return float(-(nz * np.log(nz)).sum())


def exact_hv_curve(p, r, n_list, reference_point=(0.0, 0.0)) -> dict[int, float]:
    """`E[HV_N]` for many N at once, sharing one survival grid.

    Algebraically identical to calling `metrics.exact_expected_hypervolume`
    once per N -- the grid `S` does not depend on N, only the dominated
    fraction `1 - (1 - S)^N` does.  On the largest target that is an 11x
    saving.  `verify.py` asserts exact float equality against the repository
    function it replaces.
    """
    pt = torch.as_tensor(np.ascontiguousarray(p), dtype=torch.float64).flatten()
    rt = torch.as_tensor(np.ascontiguousarray(r), dtype=torch.float64).reshape(-1, 2)
    rx, ry = reference_point
    keep = (pt > 0) & (rt[:, 0] > rx) & (rt[:, 1] > ry)
    pt, rt = pt[keep], rt[keep]
    if pt.numel() == 0:
        return {N: 0.0 for N in n_list}

    xs, xi = torch.unique(rt[:, 0], return_inverse=True)
    ys, yi = torch.unique(rt[:, 1], return_inverse=True)
    P = torch.zeros((xs.numel(), ys.numel()), dtype=torch.float64)
    P.index_put_((xi, yi), pt, accumulate=True)
    S = P.flip(0).cumsum(0).flip(0)
    S = S.flip(1).cumsum(1).flip(1)
    S = S.clamp(0.0, 1.0)
    del P

    dx = xs - torch.cat([xs.new_tensor([rx]), xs[:-1]])
    dy = ys - torch.cat([ys.new_tensor([ry]), ys[:-1]])
    area = dx[:, None] * dy[None, :]
    surv = 1.0 - S
    del S
    return {N: float((area * (1.0 - surv.pow(N))).sum()) for N in n_list}


def ceiling_distribution(p_shape: int, pos: np.ndarray, value: np.ndarray) -> np.ndarray:
    """The best distribution reachable under a uniform, frozen position prior.

    Post-training can only reshape `p(aa | position)`; `p(position) = 1/L` is
    fixed by `generator.sample`.  Putting all conditional mass on the highest
    `value` amino acid at every position therefore first-order stochastically
    dominates every reachable distribution, so it simultaneously maximises
    `E[max]` at *every* N.  It is the exact ceiling for research question 1.
    """
    out = np.zeros(p_shape, dtype=np.float64)
    order = np.lexsort((-value, pos))
    first = np.ones(pos.size, dtype=bool)
    first[1:] = pos[order][1:] != pos[order][:-1]
    winners = order[first]
    out[winners] = 1.0 / winners.size
    return out


def floor_distribution(p_shape: int, pos: np.ndarray, value: np.ndarray) -> np.ndarray:
    return ceiling_distribution(p_shape, pos, -value)


# --------------------------------------------------------------- per-run

def analyse_run(target, method, seed, run_name, step, df, p, r, pos,
                base_p, ref_quantiles):
    """All scalar summaries for one run."""
    a, b = r[:, 0], r[:, 1]
    rec = dict(target=target, method=method, seed=seed, run_name=run_name,
               checkpoint_step=step, n_candidates=int(p.size),
               sequence_length=R.SEQ_LENGTH[target],
               property_1="activity", property_2=R.PROPERTY_2[target],
               activity_head=R.ACTIVITY_HEAD[target], eta=R.ETA.get(method))

    for name, v in (("activity", a), ("property2", b)):
        mean, sd = weighted_moments(p, v)
        rec[f"{name}_mean"] = mean
        rec[f"{name}_sd"] = sd
        for q in QUANTILES:
            rec[f"{name}_q{q:g}"] = weighted_quantile(p, v, q)

    # Joint second moments under the learned distribution.
    ma, mb = rec["activity_mean"], rec["property2_mean"]
    cov = float((p * (a - ma) * (b - mb)).sum())
    rec["covariance"] = cov
    denom = rec["activity_sd"] * rec["property2_sd"]
    rec["correlation"] = float(cov / denom) if denom > 0 else float("nan")

    # Diversity / concentration.
    rec["entropy_nats"] = shannon_entropy(p)
    rec["effective_support_size"] = float(np.exp(rec["entropy_nats"]))
    rec["max_single_candidate_prob"] = float(p.max())
    srt = np.sort(p)[::-1]
    for k in (1, 10, 100, 1000):
        rec[f"mass_top{k}_candidates"] = float(srt[:k].sum())
    rec["tv_distance_from_pretrained"] = total_variation(p, base_p)

    # Tail mass above *pretrained* reference thresholds (fixed per target, so
    # the same bar is used for every method).
    for q, thr in ref_quantiles.items():
        rec[f"mass_activity_above_pretrained_q{q:g}"] = float(p[a >= thr].sum())

    # Exact budget curves.  The hypervolume grid is shared across N.
    hv = exact_hv_curve(p, r, N_GRID)
    for N in N_GRID:
        rec[f"exact_expected_max_activity_N{N}"] = metrics.exact_expected_max(t(p), t(a), N)
        rec[f"exact_expected_max_property2_N{N}"] = metrics.exact_expected_max(t(p), t(b), N)
        rec[f"exact_expected_hypervolume_N{N}"] = hv[N]
        rec[f"expected_unique_mutations_N{N}"] = metrics.expected_unique_mutations(t(p), N)
    return rec


def histogram_rows(target, method, seed, run_name, step, p, r):
    edges = np.linspace(0.0, 1.0, HIST_BINS + 1)
    rows = []
    for prop, v in (("activity", r[:, 0]), ("property2", r[:, 1])):
        idx = np.clip(np.digitize(v, edges) - 1, 0, HIST_BINS - 1)
        mass = np.zeros(HIST_BINS)
        np.add.at(mass, idx, p)
        count = np.bincount(idx, minlength=HIST_BINS)
        for i in range(HIST_BINS):
            rows.append(dict(
                target=target, method=method, seed=seed, run_name=run_name,
                checkpoint_step=step, property=prop,
                bin_index=i, bin_left=edges[i], bin_right=edges[i + 1],
                bin_center=0.5 * (edges[i] + edges[i + 1]),
                probability_mass=mass[i],
                density=mass[i] * HIST_BINS,
                n_candidates_in_bin=int(count[i])))
    return rows


def ccdf_rows(target, method, seed, run_name, step, p, r):
    rows = []
    for prop, v in (("activity", r[:, 0]), ("property2", r[:, 1])):
        order = np.argsort(v, kind="mergesort")
        vs, ps = v[order], p[order]
        cum = np.cumsum(ps)
        for x in CCDF_GRID:
            j = int(np.searchsorted(vs, x, side="left"))
            ccdf = 1.0 - (cum[j - 1] if j > 0 else 0.0)
            rows.append(dict(
                target=target, method=method, seed=seed, run_name=run_name,
                checkpoint_step=step, property=prop,
                threshold=float(x), ccdf=float(min(max(ccdf, 0.0), 1.0))))
    return rows


def joint_rows(target, method, seed, run_name, step, p, r):
    edges = np.linspace(0.0, 1.0, JOINT_BINS + 1)
    ia = np.clip(np.digitize(r[:, 0], edges) - 1, 0, JOINT_BINS - 1)
    ib = np.clip(np.digitize(r[:, 1], edges) - 1, 0, JOINT_BINS - 1)
    mass = np.zeros((JOINT_BINS, JOINT_BINS))
    np.add.at(mass, (ia, ib), p)
    count = np.zeros((JOINT_BINS, JOINT_BINS), dtype=np.int64)
    np.add.at(count, (ia, ib), 1)
    rows = []
    for i in range(JOINT_BINS):
        for j in range(JOINT_BINS):
            if count[i, j] == 0 and mass[i, j] == 0.0:
                continue            # keep the table sparse; empty cells are zero
            rows.append(dict(
                target=target, method=method, seed=seed, run_name=run_name,
                checkpoint_step=step,
                activity_bin=i, property2_bin=j,
                activity_center=0.5 * (edges[i] + edges[i + 1]),
                property2_center=0.5 * (edges[j] + edges[j + 1]),
                probability_mass=mass[i, j],
                n_candidates_in_bin=int(count[i, j])))
    return rows


# ------------------------------------------------------- coverage (RQ2)

def pareto_mask(r: np.ndarray, eps: float = 0.0) -> np.ndarray:
    """Candidates not dominated by more than `eps` in the shared candidate space.

    `x` is removed iff some `y` satisfies `y >= x + eps` in both coordinates
    with strict improvement somewhere.  `eps = 0` is the exact Pareto front;
    mutual ties are all kept.  Verified against the brute-force definition in
    `verify.py`.
    """
    a, b = r[:, 0], r[:, 1]
    keep = np.zeros(a.size, dtype=bool)
    order = np.argsort(-a, kind="mergesort")          # a descending
    a_s, b_s = a[order], b[order]
    # Group boundaries of equal activity.
    starts = np.flatnonzero(np.r_[True, a_s[1:] != a_s[:-1]])
    bounds = np.r_[starts, a_s.size]
    best_b_before = -np.inf
    for g in range(starts.size):
        lo, hi = bounds[g], bounds[g + 1]
        grp_b = b_s[lo:hi]
        grp_max = grp_b.max()
        if eps == 0.0:
            # Dominated by an earlier (strictly larger activity) point iff
            # that point's b is >= this b; within the group, only the maximal
            # b survives.
            alive = (grp_b == grp_max) & (grp_b > best_b_before)
        else:
            alive = (grp_b > grp_max - eps) & (grp_b > best_b_before - eps)
        keep[order[lo:hi]] = alive
        best_b_before = max(best_b_before, grp_max)
    return keep


def coverage_stats(p, r, front, front_rank, eps_front, eps_rank, thresholds):
    """How the learned mass is spread over the 2-D objective space."""
    a, b = r[:, 0], r[:, 1]
    out = {}
    out["mass_on_pareto_front"] = float(p[front].sum())
    out["mass_on_eps_pareto_front"] = float(p[eps_front].sum())
    # Spread *along* the frontier: entropy of the mass assigned to (eps-)
    # frontier points, ranked by activity.  High = mass spread over many
    # distinct trade-offs rather than piled on one corner.
    for tag, mask, rank in (("frontier", front, front_rank),
                            ("eps_frontier", eps_front, eps_rank)):
        pf = p[mask]
        if pf.sum() > 0:
            w = pf / pf.sum()
            rk = rank[mask]
            mu = float((w * rk).sum())
            out[f"{tag}_mass_entropy_nats"] = shannon_entropy(w)
            out[f"{tag}_effective_points"] = float(np.exp(shannon_entropy(w)))
            out[f"{tag}_mean_rank_position"] = mu
            out[f"{tag}_rank_sd"] = float(np.sqrt((w * (rk - mu) ** 2).sum()))
        else:
            for k in ("mass_entropy_nats", "effective_points",
                      "mean_rank_position", "rank_sd"):
                out[f"{tag}_{k}"] = float("nan")
    # Trade-off axes: the sum direction is what equal-weight scalarization
    # optimises; the difference direction is the trade-off it cannot see.
    s, d = (a + b) / 2.0, (a - b) / 2.0
    for name, v in (("sum_axis", s), ("diff_axis", d)):
        mean, sd = weighted_moments(p, v)
        out[f"{name}_mean"] = mean
        out[f"{name}_sd"] = sd
    # The practically meaningful multi-objective region: jointly good on both
    # properties.  The exact Pareto front of this candidate space is tiny (a
    # couple of near-dominating variants), so frontier mass alone cannot
    # separate methods; `thresholds` are candidate-space quantiles, fixed per
    # target and therefore identical across methods.
    for q, (ta, tb) in thresholds.items():
        out[f"mass_both_above_q{q:g}"] = float(p[(a >= ta) & (b >= tb)].sum())
        out[f"mass_activity_above_q{q:g}"] = float(p[a >= ta].sum())
        out[f"mass_property2_above_q{q:g}"] = float(p[b >= tb].sum())

    # Occupancy of the 2-D space at the analysis binning.
    edges = np.linspace(0.0, 1.0, JOINT_BINS + 1)
    ia = np.clip(np.digitize(a, edges) - 1, 0, JOINT_BINS - 1)
    ib = np.clip(np.digitize(b, edges) - 1, 0, JOINT_BINS - 1)
    cell = np.zeros(JOINT_BINS * JOINT_BINS)
    np.add.at(cell, ia * JOINT_BINS + ib, p)
    out["joint_cell_entropy_nats"] = shannon_entropy(cell)
    out["joint_effective_cells"] = float(np.exp(out["joint_cell_entropy_nats"]))
    out["occupied_cells_mass99"] = int(
        np.searchsorted(np.cumsum(np.sort(cell)[::-1]), 0.99) + 1)
    return out


# --------------------------------------------------------------- driver

def main() -> None:
    summary, joint, hists, ccdfs, jhists, budget = [], [], [], [], [], []
    flags: list[dict] = []
    fingerprints: dict[str, dict[str, str]] = {}

    for target in R.TARGET_ORDER:
        print(f"[{target}]", flush=True)
        cache = {}
        for method in R.METHOD_ORDER:
            for run_name, seed in R.RUNS[target][method]:
                cache[run_name] = R.load_run(run_name)

        # --- consistency: identical candidate space and rewards per target
        fps = {rn: R.candidate_fingerprint(df) for rn, df in cache.items()}
        fingerprints[target] = fps
        if len(set(fps.values())) != 1:
            flags.append(dict(target=target, kind="reward_table_mismatch",
                              detail=json.dumps(fps)))
            print("  !! reward table mismatch", flush=True)

        base_run = R.RUNS[target]["pretrained"][0][0]
        base_df = cache[base_run]
        base_p, base_r = R.probs_and_rewards(base_df)
        pos = R.position_index(base_df)

        ref_quantiles = {q: weighted_quantile(base_p, base_r[:, 0], q)
                         for q in (0.90, 0.99)}

        # The candidate space is shared across methods, so the frontier is a
        # property of the target, computed once from the pretrained run's
        # reward columns (identical in every run; asserted by fingerprint).
        # Candidate-space quantile thresholds (unweighted over the shared
        # candidate set), fixed per target so every method faces the same bar.
        cand_thresholds = {q: (float(np.quantile(base_r[:, 0], q)),
                               float(np.quantile(base_r[:, 1], q)))
                           for q in (0.90, 0.99)}

        front = pareto_mask(base_r)
        eps_front = pareto_mask(base_r, eps=EPS_FRONT)

        def activity_rank(mask):
            """Rank of each masked point along the activity axis, in [0, 1]."""
            out = np.zeros(base_r.shape[0])
            idx = np.flatnonzero(mask)
            ordr = idx[np.argsort(base_r[idx, 0], kind="mergesort")]
            out[ordr] = (np.linspace(0.0, 1.0, ordr.size) if ordr.size > 1
                         else np.zeros(ordr.size))
            return out

        fr, efr = activity_rank(front), activity_rank(eps_front)

        # --- the reachability bracket (uniform position prior is frozen)
        synth = {
            "candidate_space_uniform": np.full(base_p.size, 1.0 / base_p.size),
            "activity_ceiling": ceiling_distribution(base_p.size, pos, base_r[:, 0]),
            "activity_floor": floor_distribution(base_p.size, pos, base_r[:, 0]),
        }

        work = [(m, s, rn, R.CHECKPOINT_STEP.get(m, R.DEFAULT_STEP),
                 cache[rn], *R.probs_and_rewards(cache[rn]))
                for m in R.METHOD_ORDER for rn, s in R.RUNS[target][m]]
        for name, sp in synth.items():
            work.append((name, -1, name, -1, base_df, sp, base_r))

        for method, seed, run_name, step, df, p, r in work:
            if not np.isclose(p.sum(), 1.0, atol=1e-9):
                flags.append(dict(target=target, kind="probability_sum",
                                  detail=f"{run_name}: {p.sum():.17g}"))
            rec = analyse_run(target, method, seed, run_name, step, df, p, r,
                              pos, base_p, ref_quantiles)
            summary.append(rec)

            jrec = dict(target=target, method=method, seed=seed,
                        run_name=run_name, checkpoint_step=step,
                        property_1="activity", property_2=R.PROPERTY_2[target],
                        n_pareto_front_candidates=int(front.sum()),
                        n_eps_pareto_front_candidates=int(eps_front.sum()),
                        eps_front=EPS_FRONT,
                        n_candidates=int(p.size))
            jrec.update({k: rec[k] for k in
                         ("activity_mean", "activity_sd", "property2_mean",
                          "property2_sd", "covariance", "correlation",
                          "entropy_nats", "effective_support_size")})
            jrec.update(coverage_stats(p, r, front, fr, eps_front, efr, cand_thresholds))
            jrec.update({f"exact_expected_hypervolume_N{N}":
                         rec[f"exact_expected_hypervolume_N{N}"] for N in N_GRID})
            joint.append(jrec)

            for N in N_GRID:
                budget.append(dict(
                    target=target, method=method, seed=seed, run_name=run_name,
                    checkpoint_step=step, N=N,
                    exact_expected_max_activity=rec[f"exact_expected_max_activity_N{N}"],
                    exact_expected_max_property2=rec[f"exact_expected_max_property2_N{N}"],
                    exact_expected_hypervolume=rec[f"exact_expected_hypervolume_N{N}"],
                    expected_unique_mutations=rec[f"expected_unique_mutations_N{N}"],
                    estimator="exact"))

            hists += histogram_rows(target, method, seed, run_name, step, p, r)
            ccdfs += ccdf_rows(target, method, seed, run_name, step, p, r)
            jhists += joint_rows(target, method, seed, run_name, step, p, r)
            print(f"  {method:26s} seed={seed:<3d} "
                  f"E[max@10]={rec['exact_expected_max_activity_N10']:.5f} "
                  f"E[HV@10]={rec['exact_expected_hypervolume_N10']:.5f}", flush=True)

        # --- cross-check: per-run exact hypervolume against each run's own
        # final_metrics.json.  Only the hypervolume key is comparable there:
        # `expected_max_activity_N*` in final_metrics.json is in **raw
        # predictor units**, not normalised ones (OXDA pretrained: 1.00491 raw
        # vs 0.71745 normalised), so it is deliberately not compared here.
        # The normalised published values live in method_metrics.csv and are
        # checked per (target, method) below.
        for method in R.METHOD_ORDER:
            for run_name, seed in R.RUNS[target][method]:
                fm = json.loads((R.RESULTS / run_name / "final_metrics.json").read_text())
                fm = fm.get("final", fm)
                key = f"exact_expected_hypervolume_N{PRIMARY_N}"
                if fm.get(key) is None:
                    continue
                mine = next(x for x in summary if x["run_name"] == run_name)
                delta = abs(fm[key] - mine[key])
                if delta > 5e-9:
                    flags.append(dict(
                        target=target, kind="metric_disagreement",
                        detail=f"{run_name} {key}: published={fm[key]!r} "
                               f"recomputed={mine[key]!r} delta={delta:.3g}"))

    # --- cross-check the matched-seed aggregates against the Phase 4 tables.
    # `method_metrics.csv` stores the normalised headline numbers, so this is
    # the comparison that validates the whole pipeline end to end.
    mm_path = R.RESULTS / "cross_enzyme" / "method_metrics.csv"
    if mm_path.exists():
        mm = pd.read_csv(mm_path)
        sdf = pd.DataFrame(summary)
        name_map = {"base": "pretrained", "mean_activity": "mean_activity",
                    "best_of_n": "best_of_n", "scalarized": "scalarized",
                    "hypervolume": "hypervolume"}
        checks = [("bon10_mean", f"exact_expected_max_activity_N{PRIMARY_N}"),
                  ("hv10_mean", f"exact_expected_hypervolume_N{PRIMARY_N}"),
                  ("mean_activity_norm", "activity_mean"),
                  ("joint_entropy_nats", "entropy_nats")]
        for _, row in mm.iterrows():
            method = name_map.get(row["method"])
            if method is None:
                continue
            g = sdf[(sdf.target == row["target"]) & (sdf.method == method)
                    & sdf.seed.isin(R.MATCHED_SEEDS)]
            if g.empty:
                continue
            # The published OXDA hypervolume aggregate pools 8 seeds; this
            # analysis reports the matched 3.  Compare only when the seed sets
            # agree, and record the difference otherwise rather than hide it.
            same_seeds = int(row["n_seeds"]) == len(g)
            for pub_col, my_col in checks:
                if pd.isna(row.get(pub_col)):
                    continue
                delta = abs(float(row[pub_col]) - float(g[my_col].mean()))
                if delta <= 1e-9:
                    continue
                flags.append(dict(
                    target=row["target"],
                    kind="aggregate_disagreement" if same_seeds
                         else "aggregate_seed_set_differs",
                    detail=f"{method} {pub_col}: published={row[pub_col]!r} "
                           f"(n_seeds={row['n_seeds']}) recomputed="
                           f"{g[my_col].mean()!r} (n={len(g)}) delta={delta:.3g}"))
    else:
        flags.append(dict(target="*", kind="missing_crosscheck_source",
                          detail=str(mm_path)))

    TABLES.mkdir(parents=True, exist_ok=True)
    def dump(rows, name):
        df = pd.DataFrame(rows)
        df.to_csv(TABLES / name, index=False, float_format="%.17g")
        print(f"wrote {name}: {len(df)} rows", flush=True)

    dump(summary, "reward_summary.csv")
    dump(joint, "joint_summary.csv")
    dump(budget, "budget_curves.csv")
    dump(hists, "reward_histograms.csv")
    dump(ccdfs, "reward_ccdf.csv")
    dump(jhists, "joint_histograms.csv")

    (OUT / "_flags.json").write_text(json.dumps(
        {"flags": flags, "candidate_fingerprints": fingerprints}, indent=2))
    print(f"\n{len(flags)} flag(s)")
    for f in flags:
        print("  ", f)


if __name__ == "__main__":
    main()
