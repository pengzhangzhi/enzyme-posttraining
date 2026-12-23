# Run `tune_OXDA_RHOTO_scalarized_affine_rwr_eta60_learning_rate1e-05_seed901`

- objective: **scalarized** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 901
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.32103 | +0.6549 |
| Mean expression (exact) | -0.779331 | -0.156825 | +0.6225 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.32823 | +0.3233 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.486421 | +0.03304 |
| Joint entropy (nats) | 8.11427 | 6.34459 | -1.77 |
| Effective substitutions / position | 9.18079 | 1.56429 | -7.617 |
| Expected unique mutations in 10 | 9.97672 | 9.90048 | -0.07623 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
