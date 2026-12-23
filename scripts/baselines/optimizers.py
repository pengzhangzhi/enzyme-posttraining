#!/usr/bin/env python3
"""Phase 5 sections 5-6: the optimizers, on a tabular categorical policy.

Every arm optimises the *same* policy class (softmax over `K` outcomes) with
the *same* optimiser (Adam), learning rate, step count and batch size, and
draws its samples on-policy from the current iterate.  The only thing that
differs is how a batch of per-sample marginal rewards `g` becomes a loss.

The marginal reward `g` itself is produced by the repository's own
`objectives.marginal_reward`, unchanged -- so an arm here and an enzyme run
share the objective code exactly, and any difference is the update rule.

Arms
----
`uniform` / `initial`
    No training.  References only.

`rejection` -- rejection fine-tuning (RAFT / best-of-n distillation)
    Keep the top `q` fraction of the batch by `g`, then do plain maximum
    likelihood on the survivors: `loss = mean_{i in top-q} CE(x_i)`.  This is
    the simplest "filter then imitate" method and needs no reward scale.

`exp_rwr` -- exponential reward-weighted regression
    `w = exp(g / beta)`, `loss = mean(w * CE)`.  This is the discrete
    counterpart of ORW-CFM (arXiv:2502.06061), whose weighted flow-matching
    loss has the fixed point `p_new ∝ p_old * w`; it is also the inner solver
    form that HVFT (arXiv:2611.05207) uses, `p_{k+1} ∝ p_k * exp(eta * g)`.
    Weights are normalised by their batch mean so `beta` sets the *shape* of
    the weighting and not the effective learning rate -- without this, exp
    weighting is unfairly penalised at small `beta` because Adam partly but
    not wholly absorbs the scale.

`reinforce` -- centred REINFORCE / vanilla policy gradient
    `loss = -mean((g - mean g) * log p(x))`.  Signed advantages: outcomes
    below the batch mean are actively pushed down.

`grpo` -- GRPO
    z-scored advantage `A = (g - mean g) / std g`, PPO-style clipped ratio
    against the sampling policy, `n_inner` gradient steps per batch of
    rollouts (so it is genuinely off-policy within a batch, as in the
    original).  With `n_inner = 1` and no clipping it reduces to a scaled
    `reinforce`, which is a useful internal consistency check.

`ours` -- positive affine reward weighting
    `w = 1 + eta * minmax(g)`, `loss = mean(w * CE)`.  Weights lie in
    [1, 1+eta] and are always detached.  Every sample is pushed *up*; the
    objective only modulates by how much.

`exact`
    Ascend the exact population objective by autodiff through the closed-form
    value.  No sampling, so no estimator variance: this is the ceiling any
    sampling method could reach on this landscape, not a competing method.

Fairness notes
--------------
* All stochastic arms consume the same number of reward evaluations per step
  (`batch_size`), so "equal compute" means equal reward queries as well as
  equal gradient steps.  `rejection` is the exception worth naming: it uses
  all `B` reward evaluations but updates on only `q*B` samples, which is a
  real property of the method, not a handicap we imposed.
* `exact` sees no samples at all and is reported separately, never as a
  baseline that the others "lose" to.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from objectives import marginal_reward, minmax_norm  # noqa: E402
import categorical_benchmark as cb  # noqa: E402

ARMS = ("uniform", "initial", "rejection", "exp_rwr", "reinforce", "grpo",
        "ours", "exact")
STOCHASTIC = ("rejection", "exp_rwr", "reinforce", "grpo", "ours")


@dataclass
class RunConfig:
    arm: str
    objective: str = "best_of_n"
    landscape: str = "dense"
    K: int = 512
    landscape_seed: int = 0
    seed: int = 0
    steps: int = 300
    batch_size: int = 256
    lr: float = 0.05
    N: int = 10
    M: int = 32
    n_alpha: int = 16
    # arm hyperparameters
    eta: float = 20.0          # ours
    beta: float = 0.1          # exp_rwr
    top_q: float = 0.25        # rejection
    clip: float = 0.2          # grpo
    n_inner: int = 2           # grpo
    # diagnostics
    grad_var_every: int = 50
    grad_var_reps: int = 16
    eval_every: int = 10
    extra: dict = field(default_factory=dict)


def _g_of(samples: torch.Tensor, land: cb.Landscape, cfg: RunConfig,
          gen: torch.Generator) -> torch.Tensor:
    """Per-sample marginal reward, via the repository's own objective code."""
    r = land.rewards[samples]                       # [B, 2]
    return marginal_reward(r, cfg.objective, N=cfg.N, M=cfg.M,
                           alpha=0.5, generator=gen, n_alpha=cfg.n_alpha)


def _loss(arm: str, logp: torch.Tensor, samples: torch.Tensor,
          g: torch.Tensor, cfg: RunConfig,
          logp_old: torch.Tensor | None = None) -> torch.Tensor:
    """Loss for one arm given sampled outcomes and their marginal rewards.

    `logp` is the current log-probability of every outcome, `[K]`;
    `CE(x_i) = -logp[x_i]`.  `g` is always detached before use.
    """
    g = g.detach()
    ce = -logp[samples]                              # [B]

    if arm == "ours":
        w = 1.0 + cfg.eta * minmax_norm(g)
        return (w.detach() * ce).mean()

    if arm == "exp_rwr":
        w = torch.exp(minmax_norm(g) / cfg.beta)
        w = w / w.mean().clamp(min=1e-12)            # batch-mean normalised
        return (w.detach() * ce).mean()

    if arm == "rejection":
        k = max(1, int(round(cfg.top_q * g.shape[0])))
        keep = torch.topk(g, k).indices
        return ce[keep].mean()

    if arm == "reinforce":
        adv = g - g.mean()
        return -(adv * logp[samples]).mean()

    if arm == "grpo":
        adv = (g - g.mean()) / g.std().clamp(min=1e-8)
        ratio = torch.exp(logp[samples] - logp_old[samples].detach())
        unclipped = ratio * adv
        clipped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv
        return -torch.min(unclipped, clipped).mean()

    raise ValueError(f"{arm!r} has no sampling loss")


def _grad_diagnostics(logits: torch.Tensor, land: cb.Landscape,
                      cfg: RunConfig, gen: torch.Generator) -> dict:
    """Variance and bias of an arm's stochastic gradient at a fixed point.

    Draws `grad_var_reps` independent batches at the *same* parameters and
    compares their gradients with each other (variance) and with the exact
    population gradient of the arm's own objective (bias, as a cosine).  A
    high-variance but well-aimed estimator and a low-variance but misaimed
    one are different failures; reporting only one number would hide that.
    """
    grads = []
    for _ in range(cfg.grad_var_reps):
        l = logits.detach().clone().requires_grad_(True)
        logp = torch.log_softmax(l, 0)
        s = torch.multinomial(logp.detach().exp(), cfg.batch_size,
                              replacement=True, generator=gen)
        g = _g_of(s, land, cfg, gen)
        loss = _loss(cfg.arm, logp, s, g, cfg, logp_old=logp)
        loss.backward()
        grads.append(l.grad.detach().clone())
    G = torch.stack(grads)                           # [R, K]
    mean = G.mean(0)
    var = G.var(0, unbiased=True).sum()              # trace of covariance

    l = logits.detach().clone().requires_grad_(True)
    val = cb.exact_objective(torch.softmax(l, 0), land, cfg.objective,
                             N=cfg.N, n_alpha=cfg.n_alpha)
    val.backward()
    exact_g = l.grad.detach()                        # ascent direction
    cos = torch.nn.functional.cosine_similarity(
        -mean[None, :], exact_g[None, :]).item()     # -grad(loss) vs +grad(obj)
    snr = (mean.norm() ** 2 / var.clamp(min=1e-30)).item()
    return {"grad_var_trace": float(var),
            "grad_mean_norm": float(mean.norm()),
            "grad_cos_to_exact": cos,
            "grad_snr": snr}


def run(cfg: RunConfig) -> dict:
    """Train one arm; return its trajectory and summary."""
    land = cb.make_landscape(cfg.landscape, K=cfg.K, seed=cfg.landscape_seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    p0 = land.p0

    def snapshot(step: int, probs: torch.Tensor, train_time: float,
                 n_reward_evals: int) -> dict:
        row = {"step": step,
               "objective_value": float(cb.exact_objective(
                   probs, land, cfg.objective, N=cfg.N, n_alpha=cfg.n_alpha)),
               "kl_from_init": float(cb.kl_from(probs, p0)),
               "entropy_nats": float(cb.entropy(probs)),
               "mean_activity": float(cb.exact_mean(probs, land.rewards[:, 0])),
               "train_time_s": train_time,
               "reward_evals": n_reward_evals}
        # Always report every headline metric, not just the trained one, so a
        # method cannot look good only on its own objective.
        for name in ("mean_activity", "best_of_n", "hypervolume",
                     "preference_best_of_n"):
            row[f"obj_{name}"] = float(cb.exact_objective(
                probs, land, name, N=cfg.N, n_alpha=cfg.n_alpha))
        return row

    # ---- no-training reference arms -----------------------------------
    if cfg.arm in ("uniform", "initial"):
        probs = (torch.full((land.K,), 1.0 / land.K, dtype=cb.DTYPE)
                 if cfg.arm == "uniform" else p0)
        row = snapshot(0, probs, 0.0, 0)
        return {"config": vars(cfg), "trajectory": [row], "final": row,
                "diagnostics": []}

    logits = land.logits0.detach().clone().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=cfg.lr)

    traj, diags = [], []
    # Only the update itself is timed.  Exact-objective evaluation and the
    # gradient-variance probes are instrumentation that no deployed method
    # would run, so counting them would make overhead a measure of how much
    # diagnostics an arm happens to trigger.
    train_time = 0.0
    n_rewards = 0
    traj.append(snapshot(0, torch.softmax(logits, 0).detach(), 0.0, 0))

    for step in range(1, cfg.steps + 1):
        t_step = time.perf_counter()
        if cfg.arm == "exact":
            opt.zero_grad()
            val = cb.exact_objective(torch.softmax(logits, 0), land,
                                     cfg.objective, N=cfg.N,
                                     n_alpha=cfg.n_alpha)
            (-val).backward()
            opt.step()
        else:
            with torch.no_grad():
                logp_old = torch.log_softmax(logits, 0)
                samples = torch.multinomial(logp_old.exp(), cfg.batch_size,
                                            replacement=True, generator=gen)
                g = _g_of(samples, land, cfg, gen)
            n_rewards += cfg.batch_size
            n_inner = cfg.n_inner if cfg.arm == "grpo" else 1
            for _ in range(n_inner):
                opt.zero_grad()
                logp = torch.log_softmax(logits, 0)
                loss = _loss(cfg.arm, logp, samples, g, cfg,
                             logp_old=logp_old)
                loss.backward()
                opt.step()
        train_time += time.perf_counter() - t_step

        if step % cfg.eval_every == 0 or step == cfg.steps:
            traj.append(snapshot(step, torch.softmax(logits, 0).detach(),
                                 train_time, n_rewards))
        if (cfg.arm in STOCHASTIC and cfg.grad_var_every
                and step % cfg.grad_var_every == 0):
            d = _grad_diagnostics(logits, land, cfg, gen)
            d["step"] = step
            diags.append(d)

    return {"config": vars(cfg), "trajectory": traj, "final": traj[-1],
            "diagnostics": diags}
