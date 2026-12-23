#!/usr/bin/env python
"""Post-training algorithms: how a per-sample reward becomes a parameter update.

Phase 6 separates two axes that Phase 5 had partly entangled:

    objective  -- what scalar per-sample signal `g` the rollout produces
                  (mean_activity | scalarized | best_of_n | hypervolume | ...)
    algorithm  -- how `g` is turned into a gradient

`affine_rwr` is the method under study and is implemented in `train.py`
itself, untouched, so every Phase 1-5 run reproduces bit-for-bit.  The four
algorithms here are the comparison arms.  All of them consume the *same*
rollout and the *same* marginal reward `g`, so a run differs from the
reward-weighted run only in this file.

The generator is a categorical distribution over (position, amino acid) with
`p(position) = 1/L` fixed, so

    log p(x) = -ce_loss(x) - log L,

and the `- log L` term has no gradient.  Every algorithm below is therefore
written directly in terms of `nll = ce_loss(x)`.

Budget accounting (reported, never silently equalised):

    reward evaluations  = batch_size per step, identical for all five
    sampled forwards    = how many sample-level forward+backward passes the
                          algorithm needs per step.  rejection uses fewer
                          (it drops the bottom of the batch), grpo uses
                          `n_inner` times more, dpo adds a reference forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

__all__ = ["ALGORITHMS", "AlgorithmResult", "run_update"]

ALGORITHMS = ("affine_rwr", "rejection", "reinforce", "grpo", "dpo")


@dataclass
class AlgorithmResult:
    loss: float
    grad_norm: float
    weight_mean: float
    weight_min: float
    weight_max: float
    sampled_forwards: int          # forward passes over sampled items (train)
    sampled_backwards: int         # backward passes over sampled items
    reference_forwards: int        # extra no-grad forwards (dpo reference)
    extra: dict


def _micro_slices(n: int, micro: int):
    for start in range(0, n, micro):
        yield slice(start, min(start + micro, n))


def _nll_nograd(gen, positions, amino_acids, micro: int) -> torch.Tensor:
    out = []
    with torch.no_grad():
        for sl in _micro_slices(positions.numel(), micro):
            out.append(gen.ce_loss(positions[sl], amino_acids[sl]))
    return torch.cat(out)


def _clip_and_step(gen, optimizer, grad_clip) -> float:
    gn = float(torch.nn.utils.clip_grad_norm_(
        gen.model.parameters(), grad_clip if grad_clip else float("inf")))
    optimizer.step()
    return gn


# --------------------------------------------------------------- rejection


def _rejection(gen, optimizer, cfg, positions, amino_acids, g) -> AlgorithmResult:
    """Rejection fine-tuning: plain cross entropy on the top `top_q` fraction.

    This is self-training on a filtered rollout -- the standard
    best-of-batch / iterative-filtering baseline.  It uses the *rank* of `g`
    only, so it is invariant to any monotone transform of the reward.
    """
    B = positions.numel()
    k = max(1, int(round(cfg.top_q * B)))
    keep = torch.topk(g, k).indices
    pos_k, aa_k = positions[keep], amino_acids[keep]

    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for sl in _micro_slices(k, cfg.micro_batch_size):
        ce = gen.ce_loss(pos_k[sl], aa_k[sl])
        loss = ce.sum() / k
        loss.backward()
        total += float(loss)
    gn = _clip_and_step(gen, optimizer, cfg.grad_clip)
    thr = float(g[keep].min())
    return AlgorithmResult(
        loss=total, grad_norm=gn, weight_mean=k / B, weight_min=0.0, weight_max=1.0,
        sampled_forwards=k, sampled_backwards=k, reference_forwards=0,
        extra={"n_kept": k, "keep_threshold": thr},
    )


# --------------------------------------------------------------- reinforce


def _reinforce(gen, optimizer, cfg, positions, amino_acids, g) -> AlgorithmResult:
    """REINFORCE with a mean baseline: `-(g - mean g) * log p(x)`.

    Written as `+(g - mean g) * nll`, i.e. a cross entropy weighted by the
    *centred, unnormalised* advantage.  Note the contrast with `affine_rwr`,
    which weights by `1 + eta * minmax_norm(g)`: the weights here are signed
    and are not rescaled to a fixed range, so the effective step size tracks
    the raw scale of `g`.  That difference is real and is reported rather
    than tuned away.
    """
    B = positions.numel()
    adv = g - g.mean()
    if cfg.adv_norm == "std":
        adv = adv / g.std().clamp(min=1e-8)
    elif cfg.adv_norm != "center":
        raise ValueError(f"unknown adv_norm {cfg.adv_norm!r}")
    adv = adv.detach()

    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    for sl in _micro_slices(B, cfg.micro_batch_size):
        ce = gen.ce_loss(positions[sl], amino_acids[sl])
        loss = (adv[sl] * ce).sum() / B
        loss.backward()
        total += float(loss)
    gn = _clip_and_step(gen, optimizer, cfg.grad_clip)
    return AlgorithmResult(
        loss=total, grad_norm=gn,
        weight_mean=float(adv.mean()), weight_min=float(adv.min()),
        weight_max=float(adv.max()),
        sampled_forwards=B, sampled_backwards=B, reference_forwards=0,
        extra={"adv_std": float(adv.std())},
    )


# -------------------------------------------------------------------- grpo


def _grpo(gen, optimizer, cfg, positions, amino_acids, g) -> AlgorithmResult:
    """GRPO: group-normalised advantage with a clipped importance ratio.

    `n_inner` gradient steps are taken on the SAME rollout.  This matters:
    with `n_inner = 1` the policy that produced `logp_old` is the policy being
    differentiated, so the ratio is exactly 1, the clip never binds, and the
    update degenerates to std-normalised REINFORCE.  Phase 5's grpo arm had
    this degeneracy.  `n_inner >= 2` makes the clip active from the second
    inner step onward; `clip_frac` below reports how often it actually binds.

    The optional `kl_coef` adds the k3 estimator of KL(pi || pi_old) used by
    the GRPO paper, with `pi_old` the pre-update policy of this step.
    """
    B = positions.numel()
    adv = ((g - g.mean()) / g.std().clamp(min=1e-8)).detach()
    nll_old = _nll_nograd(gen, positions, amino_acids, cfg.micro_batch_size).detach()

    total = 0.0
    clipped = 0
    n_terms = 0
    ratio_dev = 0.0
    fwd = 0
    for _inner in range(cfg.n_inner):
        optimizer.zero_grad(set_to_none=True)
        for sl in _micro_slices(B, cfg.micro_batch_size):
            ce = gen.ce_loss(positions[sl], amino_acids[sl])
            log_ratio = nll_old[sl] - ce            # log p - log p_old
            ratio = torch.exp(log_ratio)
            a = adv[sl]
            unclipped = ratio * a
            clamped = ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * a
            per = -torch.min(unclipped, clamped)
            if cfg.kl_coef:
                # k3: exp(-log_ratio) + log_ratio - 1 >= 0, unbiased for KL
                per = per + cfg.kl_coef * (
                    torch.exp(-log_ratio) + log_ratio - 1.0)
            loss = per.sum() / B
            loss.backward()
            total += float(loss)
            with torch.no_grad():
                clipped += int((clamped < unclipped).sum())
                n_terms += int(a.numel())
                ratio_dev += float((ratio - 1.0).abs().sum())
            fwd += int(sl.stop - sl.start)
        gn = _clip_and_step(gen, optimizer, cfg.grad_clip)

    return AlgorithmResult(
        loss=total / cfg.n_inner, grad_norm=gn,
        weight_mean=float(adv.mean()), weight_min=float(adv.min()),
        weight_max=float(adv.max()),
        sampled_forwards=fwd + B, sampled_backwards=fwd, reference_forwards=0,
        extra={"adv_std": float(adv.std()),
               "clip_frac": clipped / max(n_terms, 1),
               "mean_abs_ratio_dev": ratio_dev / max(n_terms, 1),
               "n_inner": cfg.n_inner},
    )


# --------------------------------------------------------------------- dpo


def _dpo(gen, reference, optimizer, cfg, positions, amino_acids, g, rng
         ) -> AlgorithmResult:
    """Direct Preference Optimization on pairs drawn from the rollout.

    Supervision differs from every other arm here: DPO sees only the *sign*
    of the reward difference within a pair, never its magnitude.  Pairs are
    formed by a random disjoint matching of the on-policy batch, so the
    reward-evaluation budget is identical to the other arms; ties (equal `g`,
    common when the objective gives many exact zeros) are dropped and counted.

    This is a DPO-style adaptation to this benchmark, NOT a reproduction of
    ProteinDPO -- different base model, different preference source, different
    supervision.  See results/benchmark/proteindpo_comparison.md.

        loss = -log sigmoid( beta * [ (log p(w) - log p_ref(w))
                                    - (log p(l) - log p_ref(l)) ] )
    """
    B = positions.numel()
    perm = torch.randperm(B, device=g.device, generator=rng)
    half = (B // 2) * 2
    a_idx, b_idx = perm[0:half:2], perm[1:half:2]
    ga, gb = g[a_idx], g[b_idx]
    tie = ga == gb
    win = torch.where(ga >= gb, a_idx, b_idx)
    lose = torch.where(ga >= gb, b_idx, a_idx)
    keep = ~tie
    win, lose = win[keep], lose[keep]
    n_pairs = int(win.numel())
    if n_pairs == 0:
        return AlgorithmResult(
            loss=0.0, grad_norm=0.0, weight_mean=0.0, weight_min=0.0,
            weight_max=0.0, sampled_forwards=0, sampled_backwards=0,
            reference_forwards=0,
            extra={"n_pairs": 0, "tie_frac": 1.0, "skipped": 1},
        )

    # Interleave so each pair lands inside one micro-batch (micro is even).
    order = torch.stack([win, lose], dim=1).reshape(-1)       # [2 * n_pairs]
    pos_o, aa_o = positions[order], amino_acids[order]
    micro = cfg.micro_batch_size - (cfg.micro_batch_size % 2)

    nll_ref = _nll_nograd(reference, pos_o, aa_o, micro).detach()

    optimizer.zero_grad(set_to_none=True)
    total = 0.0
    acc = 0.0
    margin_sum = 0.0
    for sl in _micro_slices(2 * n_pairs, micro):
        ce = gen.ce_loss(pos_o[sl], aa_o[sl])
        # log p - log p_ref, per item; even rows are winners, odd are losers.
        delta = (nll_ref[sl] - ce).view(-1, 2)                 # [m, 2]
        logits = cfg.dpo_beta * (delta[:, 0] - delta[:, 1])
        per = -F.logsigmoid(logits)
        loss = per.sum() / n_pairs
        loss.backward()
        total += float(loss)
        with torch.no_grad():
            acc += float((logits > 0).sum())
            margin_sum += float(logits.sum())
    gn = _clip_and_step(gen, optimizer, cfg.grad_clip)
    return AlgorithmResult(
        loss=total, grad_norm=gn,
        weight_mean=float(cfg.dpo_beta), weight_min=0.0, weight_max=0.0,
        sampled_forwards=2 * n_pairs, sampled_backwards=2 * n_pairs,
        reference_forwards=2 * n_pairs,
        extra={"n_pairs": n_pairs, "tie_frac": float(tie.float().mean()),
               "pref_accuracy": acc / n_pairs,
               "implicit_margin": margin_sum / n_pairs, "skipped": 0},
    )


# ----------------------------------------------------------------- dispatch


def run_update(algorithm, gen, optimizer, cfg, positions, amino_acids, g,
               rng=None, reference=None) -> AlgorithmResult:
    if algorithm == "rejection":
        return _rejection(gen, optimizer, cfg, positions, amino_acids, g)
    if algorithm == "reinforce":
        return _reinforce(gen, optimizer, cfg, positions, amino_acids, g)
    if algorithm == "grpo":
        return _grpo(gen, optimizer, cfg, positions, amino_acids, g)
    if algorithm == "dpo":
        if reference is None:
            raise ValueError("dpo requires a frozen reference generator")
        return _dpo(gen, reference, optimizer, cfg, positions, amino_acids, g, rng)
    raise ValueError(f"unknown algorithm {algorithm!r}")
