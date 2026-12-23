# Run `ce_SRC_HUMAN_mean_activity_seed44`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `7891432-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -0.954646 | +1.297 |
| Mean expression (exact) | -2.15378 | -1.07701 | +1.077 |
| Expected best-of-10 activity (exact) | 3.59083 | 4.33979 | +0.749 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.506679 | +0.02782 |
| Joint entropy (nats) | 8.35396 | 6.98468 | -1.369 |
| Effective substitutions / position | 7.92346 | 2.01485 | -5.909 |
| Expected unique mutations in 10 | 9.98093 | 9.94085 | -0.04009 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
