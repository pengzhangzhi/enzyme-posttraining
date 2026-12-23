#!/usr/bin/env python
"""Unified reward-weighted post-training loop.

The whole method is three lines (see `train_step`):

    positions, aas = generator.sample(B)
    g             = marginal_reward(reward_fn(positions, aas), objective)
    loss          = ((1 + eta * minmax_norm(g)) * generator.ce_loss(positions, aas)).mean()

Everything else in this file is configuration, logging and evaluation.  The
model, optimizer and loop are *identical* across objectives -- only how the
per-sample weight is computed changes.

    python train.py --config configs/mean_activity.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import torch
import yaml

from evaluate import evaluate_generator, pick_thresholds
from generator import ESM2MutationGenerator
from objectives import marginal_reward, minmax_norm
from rewards import RewardTable, load_wild_type

REPO = Path(__file__).resolve().parent


# ---------------------------------------------------------------- config


@dataclass
class Config:
    run_name: str = "default"
    seed: int = 42
    device: str = "cuda"

    # model / data
    model_name: str = "facebook/esm2_t12_35M_UR50D"
    wild_type_fasta: str = "data/wild_type.fasta"
    predictions_csv: str = "data/predictions_fold0.csv"
    # The two property columns of `predictions_csv`, slot 0 first.  Slot 0 is
    # the objective that `best_of_n` and `mean_activity` optimise, so for the
    # cross-enzyme targets it must be that target's catalytic-activity assay,
    # whichever predictor head that happens to be.  Defaults to the OXDA
    # development target's pair, leaving every Phase 1-3 config unchanged.
    properties: tuple = ("activity", "expression")
    predictor_fold: int = 0

    # objective
    objective: str = "mean_activity"
    eta: float = 1.0
    N: int = 10                       # downstream screening budget
    M: int = 32                       # reference groups
    alpha: float = 0.5                # scalarization weight
    n_alpha: int = 16                 # preference grid for preference_best_of_n
    reference_point: tuple = (0.0, 0.0)

    # ablations (defaults reproduce the original algorithm exactly)
    reference_mode: str = "onpolicy"  # onpolicy | fixed | periodic
    reference_update_interval: int = 100   # only for reference_mode=periodic
    weighting: str = "affine"         # affine: 1+eta*g | pure: g | exp: exp(eta*g)

    # Phase 6 comparison algorithms.  `affine_rwr` is the method under study
    # and takes the original code path in `train_step` unchanged, so every
    # Phase 1-5 run reproduces exactly.  See algorithms.py.
    algorithm: str = "affine_rwr"     # affine_rwr | rejection | reinforce | grpo | dpo
    top_q: float = 0.25               # rejection FT: fraction of the batch kept
    adv_norm: str = "center"          # reinforce advantage: center | std
    clip: float = 0.2                 # grpo clip range
    n_inner: int = 2                  # grpo gradient steps per rollout (>1 -> clip active)
    kl_coef: float = 0.0              # grpo KL(pi||pi_old) penalty, k3 estimator
    dpo_beta: float = 0.1             # dpo inverse temperature

    # optimization
    batch_size: int = 256             # rollout batch size B
    micro_batch_size: int = 256       # gradient accumulation chunk
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    num_steps: int = 100
    temperature: float = 1.0
    amp: bool = True
    grad_clip: float | None = None
    max_forward_batch: int = 128

    # logging
    log_interval: int = 10
    eval_interval: int = 25
    checkpoint_interval: int = 100
    snapshot_interval: int = 0        # >0: also keep numbered checkpoints
    deterministic: bool = False       # seed alone does not reproduce a run
    results_dir: str = "results"
    eval: dict = field(default_factory=dict)

    @staticmethod
    def load(path: str | Path, overrides: dict | None = None) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        base = raw.pop("_base_", None)
        if base:
            merged = yaml.safe_load((Path(path).parent / base).read_text()) or {}
            merged.update(raw)
            raw = merged
        raw.update(overrides or {})
        known = {f for f in Config.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        cfg = Config(**raw)
        if cfg.batch_size % cfg.micro_batch_size != 0:
            raise ValueError(
                f"batch_size {cfg.batch_size} must be divisible by "
                f"micro_batch_size {cfg.micro_batch_size}"
            )
        return cfg


DEFAULT_EVAL = {
    "n_values": [1, 2, 5, 10, 20, 50, 100],
    "hv_groups": 2000,
    "hv_groups_final": 10000,
    "hv_seed": 12345,
    "exact_hv": True,
    "threshold_quantiles": [0.9, 0.99],
    "primary_N": 10,
}


# ------------------------------------------------------------ provenance


def git_version(path: Path = REPO) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        dirty = subprocess.run(
            ["git", "-C", str(path), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        if out.returncode == 0:
            return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:
        pass
    return "unknown"


def environment_record(cfg: Config) -> dict:
    import transformers
    rec = {
        "code_version": git_version(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "platform": platform.platform(),
        "node": platform.node(),
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        rec["gpu"] = torch.cuda.get_device_name(0)
        rec["gpu_count"] = torch.cuda.device_count()
    return rec


# ------------------------------------------------------------- the method


def reward_weights(g: torch.Tensor, cfg: Config) -> torch.Tensor:
    """Map marginal rewards to per-sample CE weights.

    `affine` is the method under study: `1 + eta * minmax_norm(g)`, in
    [1, 1+eta].  The other two are the ablation variants of Experiment 5 and
    are never used unless `weighting` is set explicitly.
    """
    gn = minmax_norm(g)
    if cfg.weighting == "affine":
        return 1.0 + cfg.eta * gn
    if cfg.weighting == "pure":
        return gn                      # all-zero batches are skipped upstream
    if cfg.weighting == "exp":
        return torch.exp(cfg.eta * gn)
    raise ValueError(f"unknown weighting {cfg.weighting!r}")


def train_step(
    generator: ESM2MutationGenerator,
    table: RewardTable,
    optimizer: torch.optim.Optimizer,
    cfg: Config,
    rng: torch.Generator,
    reference_rewards: torch.Tensor | None = None,
    reference_generator: "ESM2MutationGenerator | None" = None,
) -> dict:
    """One on-policy iteration.  Returns per-step diagnostics.

    `reference_rewards` is `None` for the default on-policy method, in which
    case the marginal reward draws its reference groups from this batch.
    """
    B = cfg.batch_size

    # --- 1-4. fresh on-policy rollout, cached rewards, marginal reward, weights
    with torch.no_grad():
        positions, amino_acids = generator.sample(B, generator=rng)
        rewards = table(positions, amino_acids)                     # [B, 2] raw
        rewards_n = table.normalize(rewards).float()                # [B, 2] in [0,1]
        g = marginal_reward(
            rewards_n, objective=cfg.objective, N=cfg.N, M=cfg.M,
            alpha=cfg.alpha, reference_point=tuple(cfg.reference_point),
            generator=rng, reference_rewards=reference_rewards,
            n_alpha=cfg.n_alpha,
        )
        gn_logged = minmax_norm(g)

    # ---- comparison algorithms: same rollout, same g, different update.
    if cfg.algorithm != "affine_rwr":
        from algorithms import run_update
        res = run_update(cfg.algorithm, generator, optimizer, cfg,
                         positions, amino_acids, g, rng=rng,
                         reference=reference_generator)
        flat = positions * 20 + amino_acids
        return {
            "loss": res.loss, "grad_norm": res.grad_norm,
            "weight_mean": res.weight_mean, "weight_min": res.weight_min,
            "weight_max": res.weight_max,
            "marginal_reward_mean": float(g.mean()),
            "batch_activity_mean": float(rewards[:, 0].mean()),
            "batch_expression_mean": float(rewards[:, 1].mean()),
            "n_unique_sampled": int(torch.unique(flat).numel()),
            "frac_zero_reward": float((g == 0).float().mean()),
            "reward_std": float(g.std()),
            "reward_std_normalized": float(gn_logged.std()),
            "reward_mean_normalized": float(gn_logged.mean()),
            "reward_p90_normalized": float(gn_logged.quantile(0.90)),
            "reward_evals": B,
            "sampled_forwards": res.sampled_forwards,
            "sampled_backwards": res.sampled_backwards,
            "reference_forwards": res.reference_forwards,
            "skipped": int(res.extra.get("skipped", 0)),
            **{f"alg/{k}": v for k, v in res.extra.items() if k != "skipped"},
        }

    with torch.no_grad():
        weights = reward_weights(g, cfg)
    weights = weights.detach()

    # With `pure` weighting an all-zero marginal reward gives an all-zero loss
    # and a zero gradient; skip the update rather than let the optimizer take a
    # step on numerical noise (Experiment 5 asks for this explicitly).
    if cfg.weighting == "pure" and float(weights.abs().max()) == 0.0:
        return {
            "loss": 0.0, "grad_norm": 0.0, "weight_mean": 0.0,
            "weight_min": 0.0, "weight_max": 0.0,
            "marginal_reward_mean": float(g.mean()),
            "batch_activity_mean": float(rewards[:, 0].mean()),
            "batch_expression_mean": float(rewards[:, 1].mean()),
            "n_unique_sampled": int(
                torch.unique(positions * 20 + amino_acids).numel()),
            "frac_zero_reward": float((g == 0).float().mean()),
            "reward_std": float(g.std()),
            "reward_std_normalized": float(gn_logged.std()),
            "reward_mean_normalized": float(gn_logged.mean()),
            "reward_p90_normalized": float(gn_logged.quantile(0.90)),
            "skipped": 1,
        }

    # --- 5-6. reward-weighted masked cross entropy
    # Gradient accumulation reproduces the full weighted batch mean exactly:
    # each microbatch contributes (w * ce).sum() / B.
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    for start in range(0, B, cfg.micro_batch_size):
        sl = slice(start, start + cfg.micro_batch_size)
        ce = generator.ce_loss(positions[sl], amino_acids[sl])
        loss = (weights[sl] * ce).sum() / B
        loss.backward()
        total_loss += float(loss)

    grad_norm = float(
        torch.nn.utils.clip_grad_norm_(
            generator.model.parameters(),
            cfg.grad_clip if cfg.grad_clip else float("inf"),
        )
    )
    optimizer.step()

    flat = positions * 20 + amino_acids
    return {
        "loss": total_loss,
        "grad_norm": grad_norm,
        "weight_mean": float(weights.mean()),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
        "marginal_reward_mean": float(g.mean()),
        "batch_activity_mean": float(rewards[:, 0].mean()),
        "batch_expression_mean": float(rewards[:, 1].mean()),
        "n_unique_sampled": int(torch.unique(flat).numel()),
        "frac_zero_reward": float((g == 0).float().mean()),
        "reward_std": float(g.std()),                  # raw marginal reward
        # The loss sees minmax_norm(g), so this is the spread that actually
        # enters Cov(g, grad CE).  min-max is outlier-sensitive: a right-skewed
        # g gets squashed toward 0 by division by its own maximum, which is why
        # this can be tiny even when g is dense.
        "reward_std_normalized": float(gn_logged.std()),
        "reward_mean_normalized": float(gn_logged.mean()),
        "reward_p90_normalized": float(gn_logged.quantile(0.90)),
        "reward_evals": B,
        "sampled_forwards": B,
        "sampled_backwards": B,
        "reference_forwards": 0,
        "skipped": 0,
    }


# ------------------------------------------------------------------ main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--num-steps", type=int, default=None)
    ap.add_argument("--eta", type=float, default=None)
    ap.add_argument("--algorithm", default=None,
                    help="override the post-training algorithm (Phase 6)")
    ap.add_argument("--micro-batch", type=int, default=None,
                    help="override micro_batch_size.  Memory only: gradient "
                         "accumulation reproduces the full weighted batch mean "
                         "exactly, and the gradient was verified identical to "
                         "float32 rounding (rel L2 3e-7) across micro in "
                         "{1,2,4,8}.  Lets a run fit on a smaller GPU.")
    ap.add_argument("--max-forward-batch", type=int, default=None,
                    help="override max_forward_batch (rollout forward chunk). "
                         "Memory only: the rollout is deduplicated by position "
                         "and chunked, so the chunk size cannot change which "
                         "mutations are sampled.")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any config field, e.g. --set top_q=0.05 "
                         "--set learning_rate=3e-5.  The value is coerced to "
                         "the declared type of the field.")
    ap.add_argument("--resume", action="store_true",
                    help="continue from checkpoint_last/ in the run directory")
    args = ap.parse_args()

    overrides = {
        k: v for k, v in
        {"run_name": args.run_name, "seed": args.seed,
         "num_steps": args.num_steps, "eta": args.eta,
         "algorithm": args.algorithm,
         "micro_batch_size": args.micro_batch,
         "max_forward_batch": args.max_forward_batch}.items()
        if v is not None
    }
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        field = Config.__dataclass_fields__.get(key)
        if field is None:
            raise SystemExit(f"--set: unknown config field {key!r}")
        if field.type in ("int", int):
            overrides[key] = int(raw)
        elif field.type in ("float", float):
            overrides[key] = float(raw)
        elif field.type in ("bool", bool):
            overrides[key] = raw.lower() in ("1", "true", "yes")
        else:
            overrides[key] = raw
    cfg = Config.load(args.config, overrides)
    ev = {**DEFAULT_EVAL, **(cfg.eval or {})}

    run_dir = REPO / cfg.results_dir / cfg.run_name
    (run_dir / "figures").mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    if cfg.deterministic:
        # The seed alone does NOT reproduce a run: CUDA reductions and atomics
        # are non-deterministic by default, and two runs of this code at a
        # fixed seed on the same GPU model differed by 0.013 in
        # E[best-of-10] (1.59222 vs 1.57898).  Opt-in, because it is slower
        # and because turning it on would make existing results
        # non-comparable.  warn_only so an op without a deterministic kernel
        # degrades to a warning instead of killing a queued job.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    device = torch.device(
        cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu"
    )
    rng = torch.Generator(device=device).manual_seed(cfg.seed)

    # ------------------------------------------------- reward + generator
    _, wild_type = load_wild_type(REPO / cfg.wild_type_fasta)
    table = RewardTable(REPO / cfg.predictions_csv, wild_type, device=device,
                        properties=tuple(cfg.properties))
    amp_dtype = torch.bfloat16 if (cfg.amp and device.type == "cuda") else None
    gen = ESM2MutationGenerator(
        wild_type, model_name=cfg.model_name, device=device,
        temperature=cfg.temperature, max_forward_batch=cfg.max_forward_batch,
        amp_dtype=amp_dtype,
    )

    from algorithms import ALGORITHMS
    if cfg.algorithm not in ALGORITHMS:
        raise ValueError(f"unknown algorithm {cfg.algorithm!r}; "
                         f"expected one of {ALGORITHMS}")

    optimizer = torch.optim.AdamW(
        gen.model.parameters(), lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )  # constant learning rate, no schedule

    # DPO needs a frozen copy of the pretrained policy as its reference.  It is
    # a second ESM2-35M (~140 MB) and is never updated.
    reference_generator = None
    if cfg.algorithm == "dpo":
        reference_generator = ESM2MutationGenerator(
            wild_type, model_name=cfg.model_name, device=device,
            temperature=cfg.temperature,
            max_forward_batch=cfg.max_forward_batch, amp_dtype=amp_dtype,
        )
        for prm in reference_generator.model.parameters():
            prm.requires_grad_(False)
        print("dpo: frozen reference generator loaded from the pretrained model")

    # Thresholds come from the *pretrained* model's reward quantiles, computed
    # before any update, so they are identical across methods by construction.
    # This must happen BEFORE a resume swaps in the fine-tuned weights,
    # otherwise a resumed run would silently use different thresholds.
    thresholds = pick_thresholds(gen, table, ev["threshold_quantiles"])

    start_step = 0
    if args.resume and (run_dir / "checkpoint_last" / "optimizer.pt").exists():
        ck = run_dir / "checkpoint_last"
        state = torch.load(ck / "optimizer.pt", map_location=device,
                           weights_only=False)
        gen = ESM2MutationGenerator(
            wild_type, model_name=str(ck), device=device,
            temperature=cfg.temperature, max_forward_batch=cfg.max_forward_batch,
            amp_dtype=amp_dtype,
        )
        optimizer = torch.optim.AdamW(
            gen.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
        )
        optimizer.load_state_dict(state["optimizer"])
        start_step = state["step"]
        print(f"resumed from step {start_step}")
    elif args.resume:
        print(f"--resume given but no checkpoint in {run_dir / 'checkpoint_last'}; "
              "starting from the pretrained model")

    # ------------------------------------------------------- provenance
    meta = {
        "config": asdict(cfg),
        "eval": ev,
        "thresholds": thresholds,
        "environment": environment_record(cfg),
        "reward_table": table.metadata(),
        "predictor_fold": cfg.predictor_fold,
    }
    pred_meta = Path(REPO / cfg.predictions_csv).with_suffix(".meta.json")
    if pred_meta.exists():
        pm = json.loads(pred_meta.read_text())
        meta["predictor"] = pm.get("predictor")
        meta["reward_normalization"] = pm.get("normalization")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
    (run_dir / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"run_dir: {run_dir}")
    print(f"algorithm={cfg.algorithm}")
    print(f"objective={cfg.objective} eta={cfg.eta} N={cfg.N} M={cfg.M} "
          f"B={cfg.batch_size} lr={cfg.learning_rate} steps={cfg.num_steps} seed={cfg.seed}")

    # ------------------------------------------------------------ loop
    metrics_path = run_dir / "metrics.csv"
    rows: list[dict] = []
    if args.resume and metrics_path.exists():
        rows = pd.read_csv(metrics_path).to_dict("records")

    def do_eval(step: int, final: bool = False) -> dict:
        m = evaluate_generator(
            gen, table,
            n_values=ev["n_values"],
            hv_groups=ev["hv_groups_final"] if final else ev["hv_groups"],
            hv_seed=ev["hv_seed"],
            exact_hv=ev["exact_hv"] and final,
            thresholds=thresholds,
            primary_N=ev["primary_N"],
        )
        return {f"eval/{k}": v for k, v in m.items() if not isinstance(v, (list, dict))}

    t0 = time.time()
    if start_step == 0:
        base_eval = do_eval(0)
        print("step    0 (pretrained baseline)  " + "  ".join(
            f"{k.split('/')[-1]}={v:.5g}" for k, v in base_eval.items()
            if k.split("/")[-1] in ("mean_activity", "mean_expression",
                                    "expected_max_activity_N10",
                                    "expected_hypervolume_N10",
                                    "joint_entropy_nats")))
        rows.append({"step": 0, "wall_clock_s": 0.0, **base_eval})
        pd.DataFrame(rows).to_csv(metrics_path, index=False)
    else:
        # Keep the ORIGINAL step-0 row as the baseline; re-evaluating here would
        # record the resumed model and silently corrupt every reported delta.
        base_row = next((r for r in rows if r.get("step") == 0), {})
        base_eval = {k: v for k, v in base_row.items()
                     if isinstance(k, str) and k.startswith("eval/")}
        print(f"resuming at step {start_step}; keeping the original step-0 baseline")

    # ------------------------------------------------- reference pool
    # `onpolicy` (the method) keeps this None, so marginal rewards draw their
    # reference groups from the current batch.  `fixed` freezes a pool drawn
    # from the pretrained generator; `periodic` redraws it every
    # `reference_update_interval` steps from the generator as it stands then.
    # The pool holds `batch_size` samples so the number of distinct reference
    # samples matches the on-policy case.
    if cfg.reference_mode not in ("onpolicy", "fixed", "periodic"):
        raise ValueError(f"unknown reference_mode {cfg.reference_mode!r}")

    def draw_reference_pool() -> torch.Tensor:
        with torch.no_grad():
            pos, aa = gen.sample(cfg.batch_size, generator=rng)
            return table.normalize(table(pos, aa)).float()

    reference_pool = None
    if cfg.reference_mode != "onpolicy":
        reference_pool = draw_reference_pool()
        print(f"reference_mode={cfg.reference_mode}: drew a pool of "
              f"{reference_pool.shape[0]} samples from the pretrained generator"
              + (f"; refreshing every {cfg.reference_update_interval} steps"
                 if cfg.reference_mode == "periodic" else " (frozen)"))

    for step in range(start_step + 1, cfg.num_steps + 1):
        if (cfg.reference_mode == "periodic" and step > 1
                and (step - 1) % cfg.reference_update_interval == 0):
            reference_pool = draw_reference_pool()
        stats = train_step(gen, table, optimizer, cfg, rng,
                           reference_rewards=reference_pool,
                           reference_generator=reference_generator)
        row = {"step": step, "wall_clock_s": time.time() - t0, **stats}

        if step % cfg.eval_interval == 0 or step == cfg.num_steps:
            row.update(do_eval(step, final=(step == cfg.num_steps)))

        rows.append(row)
        if step % cfg.log_interval == 0 or step == cfg.num_steps:
            pd.DataFrame(rows).to_csv(metrics_path, index=False)
            msg = (f"step {step:4d}  loss={stats['loss']:.4f}  "
                   f"gnorm={stats['grad_norm']:.3g}  "
                   f"w=[{stats['weight_min']:.2f},{stats['weight_max']:.2f}] "
                   f"uniq={stats['n_unique_sampled']}  "
                   f"t={row['wall_clock_s']:.0f}s")
            if "eval/mean_activity" in row:
                msg += (f"  | act={row['eval/mean_activity']:.5f} "
                        f"bo10={row['eval/expected_max_activity_N10']:.5f} "
                        f"hv10={row['eval/expected_hypervolume_N10']:.5f} "
                        f"H={row['eval/joint_entropy_nats']:.4f}")
            print(msg, flush=True)

        if step % cfg.checkpoint_interval == 0 or step == cfg.num_steps:
            ck = run_dir / "checkpoint_last"
            gen.save_pretrained(ck)
            torch.save({"step": step, "optimizer": optimizer.state_dict()},
                       ck / "optimizer.pt")

        # Numbered snapshots, for analyses that need the trajectory of the
        # distribution rather than just its endpoint (Experiment 2).  Off by
        # default: each snapshot is ~140 MB.
        if cfg.snapshot_interval and (step % cfg.snapshot_interval == 0
                                      or step == cfg.num_steps):
            gen.save_pretrained(run_dir / f"checkpoint_step{step:05d}")

    pd.DataFrame(rows).to_csv(metrics_path, index=False)

    # ------------------------------------------------------- final export
    from evaluate import export_distribution, write_summary
    final = evaluate_generator(
        gen, table, n_values=ev["n_values"],
        hv_groups=ev["hv_groups_final"], hv_seed=ev["hv_seed"],
        exact_hv=ev["exact_hv"], thresholds=thresholds, primary_N=ev["primary_N"],
    )
    (run_dir / "final_metrics.json").write_text(
        json.dumps({"baseline_step0": {k.replace("eval/", ""): v
                                       for k, v in base_eval.items()},
                    "final": final}, indent=2) + "\n")
    export_distribution(gen, table, run_dir / "mutation_distribution.csv")
    write_summary(run_dir, cfg, base_eval, final, meta)
    print(f"\ndone in {time.time() - t0:.0f}s -> {run_dir}")


if __name__ == "__main__":
    main()
