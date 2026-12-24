# Run `ce_CP2C9_HUMAN_hypervolume_grpo_seed43`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `dfad27d54e550614...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.73318 | -2.7267 | +0.00648 |
| Mean expression (exact) | -2.00704 | -2.06002 | -0.05298 |
| Expected best-of-10 activity (exact) | 2.6359 | 3.61041 | +0.9745 |
| Expected hypervolume of 10 (MC) | 0.688119 | 0.741339 | +0.05322 |
| Joint entropy (nats) | 8.11032 | 6.5692 | -1.541 |
| Effective substitutions / position | 6.79317 | 1.45469 | -5.338 |
| Expected unique mutations in 10 | 9.97647 | 9.92284 | -0.05364 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
