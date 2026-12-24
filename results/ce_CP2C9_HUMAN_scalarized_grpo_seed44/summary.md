# Run `ce_CP2C9_HUMAN_scalarized_grpo_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `dfad27d54e550614...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.73318 | -1.15313 | +1.58 |
| Mean expression (exact) | -2.00704 | -0.947921 | +1.059 |
| Expected best-of-10 activity (exact) | 2.6359 | 3.44026 | +0.8044 |
| Expected hypervolume of 10 (MC) | 0.688119 | 0.730249 | +0.04213 |
| Joint entropy (nats) | 8.11032 | 6.32294 | -1.787 |
| Effective substitutions / position | 6.79317 | 1.13716 | -5.656 |
| Expected unique mutations in 10 | 9.97647 | 9.91333 | -0.06314 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
