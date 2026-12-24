# Run `ce_SRC_HUMAN_scalarized_grpo_seed42`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -0.495448 | +1.756 |
| Mean expression (exact) | -2.15378 | -0.414784 | +1.739 |
| Expected best-of-10 activity (exact) | 3.59083 | 4.89408 | +1.303 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.530241 | +0.05139 |
| Joint entropy (nats) | 8.35396 | 6.43368 | -1.92 |
| Effective substitutions / position | 7.92346 | 1.16131 | -6.762 |
| Expected unique mutations in 10 | 9.98093 | 9.92148 | -0.05945 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
