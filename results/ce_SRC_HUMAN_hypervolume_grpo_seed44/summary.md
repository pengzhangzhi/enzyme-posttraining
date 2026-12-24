# Run `ce_SRC_HUMAN_hypervolume_grpo_seed44`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `b0bb92bd8bd74476...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.25125 | -1.88666 | +0.3646 |
| Mean expression (exact) | -2.15378 | -1.75209 | +0.4017 |
| Expected best-of-10 activity (exact) | 3.59083 | 5.39375 | +1.803 |
| Expected hypervolume of 10 (MC) | 0.478856 | 0.546782 | +0.06793 |
| Joint entropy (nats) | 8.35396 | 6.75034 | -1.604 |
| Effective substitutions / position | 7.92346 | 1.59394 | -6.33 |
| Expected unique mutations in 10 | 9.98093 | 9.93268 | -0.04826 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
