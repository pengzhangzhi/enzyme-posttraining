# Run `tune_OXDA_RHOTO_scalarized_affine_rwr_eta100_learning_rate3e-05_seed900`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.339694 | +0.6362 |
| Mean expression (exact) | -0.779331 | -0.240722 | +0.5386 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.32758 | +0.3227 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.487202 | +0.03382 |
| Joint entropy (nats) | 8.11427 | 6.0965 | -2.018 |
| Effective substitutions / position | 9.18079 | 1.22061 | -7.96 |
| Expected unique mutations in 10 | 9.97672 | 9.88723 | -0.08949 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
