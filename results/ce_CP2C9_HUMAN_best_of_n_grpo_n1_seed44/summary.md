# Run `ce_CP2C9_HUMAN_best_of_n_grpo_n1_seed44`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `dfad27d54e550614...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.73318 | -2.50327 | +0.2299 |
| Mean expression (exact) | -2.00704 | -2.13633 | -0.1293 |
| Expected best-of-10 activity (exact) | 2.6359 | 3.8342 | +1.198 |
| Expected hypervolume of 10 (MC) | 0.688119 | 0.737289 | +0.04917 |
| Joint entropy (nats) | 8.11032 | 6.51598 | -1.594 |
| Effective substitutions / position | 6.79317 | 1.3793 | -5.414 |
| Expected unique mutations in 10 | 9.97647 | 9.92097 | -0.0555 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
