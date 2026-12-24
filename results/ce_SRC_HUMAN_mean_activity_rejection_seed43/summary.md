# Run `ce_SRC_HUMAN_mean_activity_rejection_seed43`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -1.1986 | +1.053 |
| Mean expression (exact) | -2.15378 | -1.25849 | +0.8953 |
| Expected best-of-10 activity (exact) | 3.59083 | 4.65858 | +1.068 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.515941 | +0.03709 |
| Joint entropy (nats) | 8.35396 | 7.05291 | -1.301 |
| Effective substitutions / position | 7.92346 | 2.15712 | -5.766 |
| Expected unique mutations in 10 | 9.98093 | 9.94339 | -0.03754 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
