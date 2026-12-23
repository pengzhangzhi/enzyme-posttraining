#!/usr/bin/env python3
"""Phase 5 section 3: structured comparison with the three closest methods.

Everything here was read from the papers themselves (arXiv abstract + HTML
full text, December 2026).  Where a paper does not state something, the cell
says `not stated` rather than guessing.

The point of the table is to separate, for each prior method, the *objective*
it optimises from the *optimizer* it uses to chase that objective -- because
Phase 5's central claim is that those two choices are separable and have very
different sizes of effect.  Read that way:

  max@k (arXiv:2510.23393)     objective: E[max of k];  optimizer: GRPO
  HVFT  (arXiv:2611.05207)     objective: E[HV of n];   optimizer: KL-proximal
                                                        exponential tilt
  ORW-CFM (arXiv:2502.06061)   objective: E[r];         optimizer: exponential
                                                        reward-weighted regression

Two correspondences matter and are verified numerically elsewhere in Phase 5
rather than asserted here:

* Our `best_of_n` marginal reward, E_A[max(0, r(x) - max_A r)], and max@k's
  reward transformation r~_i = sum_j (w_ij / C(n,k)) r_j differ by an additive
  constant and a positive factor only.  Our weighting applies `minmax_norm`,
  which is invariant to exactly that class of transformation, so the two are
  the *same per-sample signal*; the methods differ in the optimizer, not the
  objective.  `verify_equivalences.py` checks this to machine precision.

* Our `hypervolume` marginal reward is HVFT's first variation
  f_{n,p}(x) = n * E_A[Delta_HV(x; A)] up to the same positive factor `n`,
  which minmax_norm again removes.  Same objective, different optimizer.

What is NOT claimed: that running `exp_rwr` reproduces ORW-CFM.  ORW-CFM is a
continuous flow-matching method with a Wasserstein-2 regulariser derived from
a bound on continuous vector fields; neither the ODE sampler nor the W2 term
transfers to a discrete categorical generator.  What transfers is its
*weighting rule* and the fixed point that rule induces.  The `exp_rwr` arm is
labelled an adaptation of that weighting rule throughout, never a
reproduction of the published algorithm.

    ./env/bin/python scripts/baselines/literature_comparison.py
"""
from __future__ import annotations

import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "baselines" / "literature_comparison.csv"

FIELDS = [
    "method", "arxiv", "title", "objective_formal", "objective_class",
    "optimizer", "gradient_estimator", "assumptions", "model_requirements",
    "regularization", "reward_granularity", "differences_from_ours",
    "faithful_comparison_possible", "what_we_implement",
    "implementation_status", "source_read",
]

ROWS = [
    {
        "method": "max@k / Best-of-N RL",
        "arxiv": "2510.23393",
        "title": ("The Best of N Worlds: Aligning Reinforcement Learning with "
                  "Best-of-N Sampling via max@k Optimisation"),
        "objective_formal": ("max@k = E_{y_1..y_k ~ pi}[ max_i r(y_i, x) ]; "
                             "general form E_{x~D} E_{y_1..y_k~pi}[ "
                             "f(r(y_1),..,r(y_k)) ] with f = max"),
        "objective_class": "set-level: expected maximum of k i.i.d. draws",
        "optimizer": "GRPO (clipped ratio + KL to reference, z-scored advantage)",
        "gradient_estimator": (
            "log-derivative trick on the joint density of k samples: "
            "grad = E[ sum_i grad log pi(y_i) * f(r) ]; for f = max this "
            "collapses to a reward transformation r~_i = sum_j (w_ij/C(n,k)) "
            "r_j with combinatorial w_ij over k-subsets (completions sorted "
            "ascending: w_ii = C(i-1,k-1), w_ij = C(j-2,k-2) for j>i). "
            "Unbiased on-policy; the off-policy variant keeps only the "
            "first-order term of the importance ratio and is approximate."),
        "assumptions": (
            "k samples i.i.d. from the policy per prompt; distinct rewards "
            "(tie handling not stated); off-policy variant needs ratio ~ 1; "
            "continuous (not binary) rewards called crucial"),
        "model_requirements": (
            "computable log pi(y|x) and its gradient; ability to draw n >= k "
            "completions per prompt and score each"),
        "regularization": ("KL to reference (beta) and PPO clipping (epsilon) "
                           "inherited from GRPO; entropy term not stated"),
        "reward_granularity": ("per-sample reward, set-level training signal "
                               "(weight depends on all n samples)"),
        "differences_from_ours": (
            "same objective family; differs in the optimizer (clipped policy "
            "gradient with signed z-scored advantages vs our positive affine "
            "reward weighting of the generative loss), in using the exact "
            "combinatorial subset weights where we use a Monte Carlo "
            "reference-group estimate, and in domain (autoregressive LLM "
            "code generation vs discrete protein generator)"),
        "faithful_comparison_possible": (
            "yes on the controlled categorical benchmark -- the reward "
            "transformation and the GRPO loss are both implementable exactly "
            "there; not on the enzyme targets without a new training run, "
            "which section 7 deliberately does not do"),
        "what_we_implement": (
            "the `grpo` arm (clipped ratio, z-scored advantage, n_inner "
            "off-policy inner steps) paired with the `best_of_n` objective"),
        "implementation_status": "adaptation of the published algorithm",
        "source_read": "arXiv abstract + HTML full text (sections 1-4.3 verbatim)",
    },
    {
        "method": "Expected Hypervolume Fine-Tuning (HVFT)",
        "arxiv": "2611.05207",
        "title": ("Multi-Objective Generative Optimization via Expected "
                  "Hypervolume Fine-Tuning"),
        "objective_formal": (
            "F_n(p) = E_{X_1..X_n ~ p}[ HV({X_1..X_n}; r_ref) ], maximised "
            "subject to -alpha * KL(p || p_0); "
            "HV(A; r_ref) = Leb( union_{x in A} [r_ref, r(x)] )"),
        "objective_class": "set-level: expected hypervolume of n i.i.d. draws",
        "optimizer": (
            "KL-proximal mirror ascent: p_{k+1} ∝ p_k * exp(eta * g), solved "
            "approximately by a scalar-reward inner solver (TR2-D2 for "
            "discrete diffusion, DiffusionNFT for flow matching)"),
        "gradient_estimator": (
            "first variation (Proposition 1): f_{n,p}(x) = n * E_{A ~ "
            "p^(n-1)}[ Delta_HV(x; A) ], estimated unbiasedly by "
            "f_hat(x) = (n/B) sum_b Delta_HV(x; A_b) with A_b drawn from the "
            "current iterate; relative smoothness constant L_n = "
            "n(n-1)C^M/4 gives geometric convergence rho = 1 - alpha*eta "
            "for exact first variations"),
        "assumptions": (
            "finite M objectives; bounded excess over the reference point "
            "((r_m - r_m_ref)_+ <= C); n candidates and background sets "
            "i.i.d. from the current iterate; step size eta <= 1/(L_n+alpha); "
            "convergence theory assumes exact first variations -- the "
            "finite-sample estimator is not covered"),
        "model_requirements": (
            "ability to sample from p_k and to evaluate the log-ratio "
            "log(p_k/p_0); demonstrated on discrete masked diffusion "
            "(peptides) and continuous flow matching (small molecules)"),
        "regularization": ("KL to the pretrained model (alpha) plus a "
                           "proximal KL to the previous iterate (1/eta); "
                           "no Wasserstein term"),
        "reward_granularity": (
            "set-level objective, per-candidate reward equal to the expected "
            "marginal hypervolume contribution, recomputed as the model moves"),
        "differences_from_ours": (
            "the marginal reward is the same functional we use; the optimizer "
            "differs (exponential KL-proximal tilt with an explicit KL "
            "anchor vs our positive affine weighting with no KL term), and "
            "HVFT recomputes background sets each outer iteration where we "
            "draw reference groups from the current on-policy batch"),
        "faithful_comparison_possible": (
            "the objective and its estimator: yes, exactly -- our "
            "`hypervolume` marginal reward is their f_{n,p}/n. The full "
            "method: no, because its inner solvers (TR2-D2, DiffusionNFT) "
            "assume a diffusion/flow generator; the `exp_rwr` arm reproduces "
            "its exponential-tilt update form on our policy class"),
        "what_we_implement": (
            "the `hypervolume` objective (identical functional) and the "
            "`exp_rwr` arm as a stand-in for the exponential-tilt optimizer"),
        "implementation_status": (
            "objective reproduced exactly; optimizer adapted (inner solver "
            "not transferable to a tabular/categorical policy)"),
        "source_read": "arXiv abstract + HTML full text (through section 3.3 verbatim)",
    },
    {
        "method": "ORW-CFM-W2 (online reward-weighted flow matching)",
        "arxiv": "2502.06061",
        "title": ("Online Reward-Weighted Fine-Tuning of Flow Matching with "
                  "Wasserstein Regularization"),
        "objective_formal": (
            "L = E_{t, x1 ~ p_theta, x ~ p_t(x|x1)}[ w(x1) * "
            "|| v_t(x;theta) - u_t(x|x1) ||^2 ] + alpha * || v_theta - "
            "v_ref ||^2, with w(x1) ∝ r(x1) (in practice exp(tau * r))"),
        "objective_class": "individual: expected per-sample reward",
        "optimizer": ("exponential reward-weighted regression on "
                      "self-generated samples (online RWR)"),
        "gradient_estimator": (
            "none -- no policy gradient is formed. Theorem 1: minimising the "
            "weighted flow-matching loss has fixed point p_new(x1) = "
            "w(x1) q(x1) / Z, i.e. the weighting itself induces the "
            "distributional update. Theorem 2 iterates this: q^N ∝ w^N q. "
            "Lemma 1: with w ∝ r > 0 and N -> infinity the iterate collapses "
            "to a Dirac at the reward maximiser -- the stated motivation for "
            "the regulariser"),
        "assumptions": (
            "w measurable, non-negative, with 0 < Z < infinity; Theorem 2 "
            "assumes the model perfectly fits each epoch's loss; the W2 bound "
            "assumes an L-Lipschitz reference vector field"),
        "model_requirements": (
            "continuous flow matching with ODE dynamics and optimal-transport "
            "paths; explicitly avoids likelihoods because ODE likelihoods are "
            "expensive. Transfer to a discrete categorical model is NOT "
            "stated and the W2 bound does not carry over"),
        "regularization": (
            "Wasserstein-2, via the bound W2^2 <= e^{2L} * integral "
            "E||v_theta1 - v_theta2||^2 dt, estimated by Monte Carlo as the "
            "squared vector-field difference from the frozen reference. KL is "
            "rejected as intractable for continuous normalising flows"),
        "reward_granularity": ("individual per-sample reward; diversity is "
                               "measured but is not part of the reward"),
        "differences_from_ours": (
            "optimises expected individual reward, not a set-level discovery "
            "objective; uses exponential rather than positive affine weights; "
            "regularises with W2 against a frozen reference where we use no "
            "explicit regulariser; continuous state space"),
        "faithful_comparison_possible": (
            "no for the published algorithm -- the ODE sampler and the W2 "
            "regulariser have no discrete counterpart. Its weighting rule and "
            "induced fixed point do transfer and are what we compare against"),
        "what_we_implement": (
            "the `exp_rwr` arm: w = exp(g/beta) normalised by its batch mean, "
            "applied to the generative loss on self-generated samples"),
        "implementation_status": (
            "weighting rule adapted to a discrete policy; NOT a reproduction "
            "of ORW-CFM-W2 (no W2 term, no flow matching) and never labelled "
            "as one"),
        "source_read": "arXiv abstract + HTML full text (through section 4.3 verbatim)",
    },
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(ROWS)
    print(f"wrote {OUT.relative_to(REPO)}  ({len(ROWS)} methods)")
    for r in ROWS:
        print(f"  arXiv:{r['arxiv']}  {r['method']}")
        print(f"      objective: {r['objective_class']}")
        print(f"      optimizer: {r['optimizer'][:70]}")
        print(f"      status:    {r['implementation_status']}")


if __name__ == "__main__":
    main()
