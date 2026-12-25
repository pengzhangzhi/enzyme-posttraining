# Run `calib_binned_seed44`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `227ac72ce6c686e7...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | 0.223964 | 0.262165 | +0.0382 |
| Mean expression (exact) | -0.779331 | -0.313707 | +0.4656 |
| Expected best-of-10 activity (exact) | 0.315671 | 0.321658 | +0.005987 |
| Expected hypervolume of 10 (MC) | 0.59786 | 0.631674 | +0.03381 |
| Joint entropy (nats) | 8.11427 | 6.18534 | -1.929 |
| Effective substitutions / position | 9.18079 | 1.33401 | -7.847 |
| Expected unique mutations in 10 | 9.97672 | 9.89142 | -0.08529 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
