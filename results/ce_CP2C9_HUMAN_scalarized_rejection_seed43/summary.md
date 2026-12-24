# Run `ce_CP2C9_HUMAN_scalarized_rejection_seed43`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `dfad27d54e550614...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.73318 | -2.14253 | +0.5907 |
| Mean expression (exact) | -2.00704 | -1.59697 | +0.4101 |
| Expected best-of-10 activity (exact) | 2.6359 | 3.26896 | +0.6331 |
| Expected hypervolume of 10 (MC) | 0.688119 | 0.726013 | +0.03789 |
| Joint entropy (nats) | 8.11032 | 7.06754 | -1.043 |
| Effective substitutions / position | 6.79317 | 2.39441 | -4.399 |
| Expected unique mutations in 10 | 9.97647 | 9.94202 | -0.03446 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
