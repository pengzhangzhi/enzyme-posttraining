# Run `ce_CP2C9_HUMAN_scalarized_dpo_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `dfad27d54e550614...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.73318 | -1.39268 | +1.341 |
| Mean expression (exact) | -2.00704 | -1.07358 | +0.9335 |
| Expected best-of-10 activity (exact) | 2.6359 | 3.40609 | +0.7702 |
| Expected hypervolume of 10 (MC) | 0.688119 | 0.730646 | +0.04253 |
| Joint entropy (nats) | 8.11032 | 6.7188 | -1.392 |
| Effective substitutions / position | 6.79317 | 1.68944 | -5.104 |
| Expected unique mutations in 10 | 9.97647 | 9.92938 | -0.04709 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
