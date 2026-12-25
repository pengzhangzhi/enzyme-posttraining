# Run `calib_isotonic_seed42`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `3cd59e951ce56c4f...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | 0.225026 | 0.26334 | +0.03831 |
| Mean expression (exact) | -0.779331 | -0.297446 | +0.4819 |
| Expected best-of-10 activity (exact) | 0.328524 | 0.342717 | +0.01419 |
| Expected hypervolume of 10 (MC) | 0.497089 | 0.53903 | +0.04194 |
| Joint entropy (nats) | 8.11427 | 6.19237 | -1.922 |
| Effective substitutions / position | 9.18079 | 1.34342 | -7.837 |
| Expected unique mutations in 10 | 9.97672 | 9.89195 | -0.08476 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
