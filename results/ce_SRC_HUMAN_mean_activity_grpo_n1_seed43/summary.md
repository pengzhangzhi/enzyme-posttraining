# Run `ce_SRC_HUMAN_mean_activity_grpo_n1_seed43`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -0.350429 | +1.901 |
| Mean expression (exact) | -2.15378 | -0.516334 | +1.637 |
| Expected best-of-10 activity (exact) | 3.59083 | 5.05463 | +1.464 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.533515 | +0.05466 |
| Joint entropy (nats) | 8.35396 | 6.56662 | -1.787 |
| Effective substitutions / position | 7.92346 | 1.32642 | -6.597 |
| Expected unique mutations in 10 | 9.98093 | 9.92616 | -0.05478 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
