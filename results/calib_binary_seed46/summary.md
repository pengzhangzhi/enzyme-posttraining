# Run `calib_binary_seed46`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 46
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `0682d60dfe342fae...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | 0.619365 | 0.888589 | +0.2692 |
| Mean expression (exact) | -0.779331 | -0.509916 | +0.2694 |
| Expected best-of-10 activity (exact) | 0.999936 | 1 | +6.384e-05 |
| Expected hypervolume of 10 (MC) | 0.622334 | 0.639447 | +0.01711 |
| Joint entropy (nats) | 8.11427 | 6.351 | -1.763 |
| Effective substitutions / position | 9.18079 | 1.57436 | -7.606 |
| Expected unique mutations in 10 | 9.97672 | 9.901 | -0.07572 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
