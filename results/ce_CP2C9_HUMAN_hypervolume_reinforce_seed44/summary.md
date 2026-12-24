# Run `ce_CP2C9_HUMAN_hypervolume_reinforce_seed44`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `dfad27d54e550614...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.73318 | -2.09741 | +0.6358 |
| Mean expression (exact) | -2.00704 | -1.5964 | +0.4106 |
| Expected best-of-10 activity (exact) | 2.6359 | 3.79157 | +1.156 |
| Expected hypervolume of 10 (MC) | 0.688119 | 0.748117 | +0.06 |
| Joint entropy (nats) | 8.11032 | 6.79983 | -1.31 |
| Effective substitutions / position | 6.79317 | 1.83203 | -4.961 |
| Expected unique mutations in 10 | 9.97647 | 9.93182 | -0.04465 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
