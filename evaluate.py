#!/usr/bin/env python
"""Comprehensive evaluation of a checkpoint's mutation distribution.

The single-mutant space is small enough to enumerate, so the generative
distribution `p(position, aa)` is computed exactly and combined with the
cached reward table.  Expected reward, expected best-of-N, discovery
probability and diversity are therefore **exact**, with no sampling noise;
only expected hypervolume falls back to Monte Carlo (with common random
numbers), and even that has an exact path.

    python evaluate.py --checkpoint results/mean_activity/checkpoint_last
    python evaluate.py --base            # the pretrained ESM2 baseline
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

import metrics as M
from generator import ESM2MutationGenerator
from rewards import CANONICAL_AA, RewardTable, load_wild_type

REPO = Path(__file__).resolve().parent


# ----------------------------------------------------------------- checks


def check_distribution(probs_cond: torch.Tensor, generator: ESM2MutationGenerator,
                       tol: float = 1e-9) -> dict:
    """Section 9.1 sanity checks on the enumerated distribution."""
    L = probs_cond.shape[0]
    row_sums = probs_cond.sum(dim=-1)
    joint = probs_cond / L
    wt_mass = float(
        probs_cond[torch.arange(L, device=probs_cond.device), generator.wt_aa_idx].abs().max()
    )
    pos_marginal = joint.sum(dim=-1)
    out = {
        "max_row_sum_error": float((row_sums - 1).abs().max()),
        "joint_sum_error": float(abs(float(joint.sum()) - 1.0)),
        "max_wild_type_probability": wt_mass,
        "max_position_marginal_error": float((pos_marginal - 1.0 / L).abs().max()),
    }
    bad = [k for k, v in out.items() if v > tol]
    if bad:
        raise AssertionError(f"enumerated distribution failed checks {bad}: {out}")
    return out


def pick_thresholds(generator: ESM2MutationGenerator, table: RewardTable,
                    quantiles: list[float]) -> dict:
    """Activity/expression thresholds from the *pretrained* model's quantiles.

    Computed before any update, so every method is scored against the same
    fixed thresholds.
    """
    probs = M.flatten(generator.joint_probabilities())
    act = M.flatten(table.activity)
    exp = M.flatten(table.expression)
    out = {}
    for q in quantiles:
        out[f"activity_q{q}"] = M.reward_quantile(probs, act, q)
        out[f"expression_q{q}"] = M.reward_quantile(probs, exp, q)
    return out


# -------------------------------------------------------------- evaluate


def evaluate_generator(
    generator: ESM2MutationGenerator,
    table: RewardTable,
    n_values: list[int] = (1, 2, 5, 10, 20, 50, 100),
    hv_groups: int = 10_000,
    hv_seed: int = 12345,
    exact_hv: bool = False,
    thresholds: dict | None = None,
    primary_N: int = 10,
    reference_point: tuple[float, float] = (0.0, 0.0),
) -> dict:
    """All distribution-level metrics for the current model state."""
    probs_cond = generator.enumerate_probabilities()          # [L, 20]
    checks = check_distribution(probs_cond, generator)
    probs = M.flatten(probs_cond / generator.L)               # joint, [K]

    act = M.flatten(table.activity)
    exp = M.flatten(table.expression)
    act_n = M.flatten(table.normalized[..., 0])
    exp_n = M.flatten(table.normalized[..., 1])
    rew_n = M.flatten(table.normalized)                       # [K, 2]

    out: dict = {"checks_" + k: v for k, v in checks.items()}

    # 9.2 exact expected reward
    out["mean_activity"] = M.expected_reward(probs, act)
    out["mean_expression"] = M.expected_reward(probs, exp)
    out["mean_activity_normalized"] = M.expected_reward(probs, act_n)
    out["mean_expression_normalized"] = M.expected_reward(probs, exp_n)

    # 9.3 exact expected best-of-N
    for N in n_values:
        out[f"expected_max_activity_N{N}"] = M.exact_expected_max(probs, act, N)
        out[f"expected_max_expression_N{N}"] = M.exact_expected_max(probs, exp, N)

    # upper tail
    for q in (0.9, 0.95, 0.99):
        out[f"activity_p{int(q * 100)}"] = M.reward_quantile(probs, act, q)
        out[f"expression_p{int(q * 100)}"] = M.reward_quantile(probs, exp, q)

    # 9.4 discovery probability
    if thresholds:
        for name, thr in thresholds.items():
            values = act if name.startswith("activity") else exp
            p1, pN = M.discovery_probability(probs, values, thr, primary_N)
            out[f"p_above_{name}"] = p1
            out[f"discovery_{name}_N{primary_N}"] = pN
        a_keys = [k for k in thresholds if k.startswith("activity")]
        e_keys = [k for k in thresholds if k.startswith("expression")]
        for ak, ek in zip(sorted(a_keys), sorted(e_keys)):
            p1, pN = M.joint_threshold_probability(
                probs, act, exp, thresholds[ak], thresholds[ek], primary_N
            )
            tag = ak.replace("activity_", "")
            out[f"p_joint_above_{tag}"] = p1
            out[f"discovery_joint_{tag}_N{primary_N}"] = pN

    # 9.5 expected hypervolume (normalised rewards, reference point (0, 0))
    for N in n_values:
        out[f"expected_hypervolume_N{N}"] = M.expected_hypervolume_mc(
            probs, rew_n, N, n_groups=hv_groups, seed=hv_seed,
            reference_point=reference_point,
        )
    if exact_hv:
        exact = M.exact_expected_hypervolume_multi(
            probs, rew_n, n_values, reference_point=reference_point
        )
        if exact is not None:
            for N, v in exact.items():
                out[f"exact_expected_hypervolume_N{N}"] = v

    # Preference-averaged best-of-N (Experiment C). Exact, like the rest: the
    # curve is evaluated on the same enumerated law, so this is the selection
    # metric for the preference objective and a free diagnostic for every
    # other run.
    for N in n_values:
        pref = M.preference_averaged_best_of_n(probs, rew_n, N=N, n_alpha=101)
        out[f"preference_averaged_best_of_n_N{N}"] = pref[
            "preference_averaged_best_of_n"]
        if N == 10:
            out["preference_worst_case_utility"] = pref["worst_case_utility"]
            out["preference_worst_case_alpha"] = pref["worst_case_alpha"]

    # 9.6 diversity
    out.update(M.entropy_metrics(probs_cond))
    for N in (10, 100):
        out[f"expected_unique_mutations_N{N}"] = M.expected_unique_mutations(probs, N)

    return out


def export_distribution(
    generator: ESM2MutationGenerator, table: RewardTable, path: str | Path
) -> pd.DataFrame:
    """Write the full mutation probability distribution joined to the rewards."""
    probs_cond = generator.enumerate_probabilities().cpu()
    L = generator.L
    rows = []
    valid = table.valid.cpu()
    raw = table.raw.cpu()
    norm = table.normalized.cpu()
    for p in range(L):
        for a in range(20):
            if not valid[p, a]:
                continue
            rows.append({
                "mutation": generator.mutation_name(p, a),
                "position": p + 1,
                "wt_aa": generator.wild_type[p],
                "mut_aa": CANONICAL_AA[a],
                "prob_aa_given_position": float(probs_cond[p, a]),
                "prob_joint": float(probs_cond[p, a]) / L,
                "activity": float(raw[p, a, 0]),
                "expression": float(raw[p, a, 1]),
                "activity_normalized": float(norm[p, a, 0]),
                "expression_normalized": float(norm[p, a, 1]),
            })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def write_summary(run_dir: Path, cfg, base_eval: dict, final: dict, meta: dict) -> None:
    """A short human-readable report for the run."""
    def b(key):
        return base_eval.get(f"eval/{key}", float("nan"))

    keys = [
        ("mean_activity", "Mean activity (exact)"),
        ("mean_expression", "Mean expression (exact)"),
        ("expected_max_activity_N10", "Expected best-of-10 activity (exact)"),
        ("expected_hypervolume_N10", "Expected hypervolume of 10 (MC)"),
        ("joint_entropy_nats", "Joint entropy (nats)"),
        ("effective_aa_per_position", "Effective substitutions / position"),
        ("expected_unique_mutations_N10", "Expected unique mutations in 10"),
    ]
    lines = [
        f"# Run `{cfg.run_name}`",
        "",
        f"- objective: **{cfg.objective}** (eta={cfg.eta}, N={cfg.N}, M={cfg.M}, "
        f"alpha={cfg.alpha})",
        f"- generator: {cfg.model_name}, full fine-tune, B={cfg.batch_size}, "
        f"lr={cfg.learning_rate}, AdamW(wd={cfg.weight_decay}), {cfg.num_steps} steps, "
        f"seed {cfg.seed}",
        f"- reward: fold {cfg.predictor_fold} of the MultiFit 2-head predictor, "
        f"cached over the full 19L space",
        f"- reward table sha256: `{meta['reward_table']['table_sha256'][:16]}...`",
        f"- code version: `{meta['environment']['code_version']}`, "
        f"GPU: {meta['environment'].get('gpu', 'cpu')}",
        "",
        "| metric | pretrained ESM2 | after post-training | change |",
        "|---|---|---|---|",
    ]
    for key, label in keys:
        v0, v1 = b(key), final.get(key, float("nan"))
        lines.append(f"| {label} | {v0:.6g} | {v1:.6g} | {v1 - v0:+.4g} |")
    lines += [
        "",
        "All \"exact\" metrics are computed by enumerating the full 19L mutation "
        "distribution, not by sampling.",
        "",
        "> These are **predictor** rewards, not measured biological fitness.  A higher "
        "training-predictor reward does not establish higher true fitness.",
    ]
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", help="directory saved by train.py (checkpoint_last)")
    ap.add_argument("--base", action="store_true",
                    help="evaluate the pretrained model instead of a checkpoint")
    ap.add_argument("--model-name", default="facebook/esm2_t12_35M_UR50D")
    ap.add_argument("--wild-type-fasta", default=str(REPO / "data" / "wild_type.fasta"))
    ap.add_argument("--predictions-csv", default=str(REPO / "data" / "predictions_fold0.csv"))
    ap.add_argument("--properties", nargs=2, default=["activity", "expression"],
                    metavar=("SLOT0", "SLOT1"),
                    help="the two property columns of --predictions-csv, slot 0 "
                         "first. Slot 0 must be the target's catalytic-activity "
                         "assay. Defaults to the OXDA development target's pair.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--hv-groups", type=int, default=10_000)
    ap.add_argument("--hv-seed", type=int, default=12345)
    ap.add_argument("--exact-hv", action="store_true")
    ap.add_argument("--threshold-quantiles", type=float, nargs="*", default=[0.9, 0.99])
    ap.add_argument("--out", help="write metrics JSON here")
    ap.add_argument("--export-distribution", help="write mutation_distribution.csv here")
    args = ap.parse_args()

    if not args.base and not args.checkpoint:
        raise SystemExit("give --checkpoint or --base")

    _, wild_type = load_wild_type(args.wild_type_fasta)
    table = RewardTable(args.predictions_csv, wild_type, device=args.device,
                        properties=tuple(args.properties))
    model_name = args.model_name if args.base else args.checkpoint
    gen = ESM2MutationGenerator(wild_type, model_name=model_name, device=args.device)

    # Thresholds always come from the pretrained model, never the checkpoint.
    base_gen = gen if args.base else ESM2MutationGenerator(
        wild_type, model_name=args.model_name, device=args.device
    )
    thresholds = pick_thresholds(base_gen, table, args.threshold_quantiles)

    out = evaluate_generator(
        gen, table, hv_groups=args.hv_groups, hv_seed=args.hv_seed,
        exact_hv=args.exact_hv, thresholds=thresholds,
    )
    out["_thresholds"] = thresholds
    out["_model"] = model_name

    print(json.dumps(out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    if args.export_distribution:
        export_distribution(gen, table, args.export_distribution)
        print(f"wrote {args.export_distribution}")


if __name__ == "__main__":
    main()
