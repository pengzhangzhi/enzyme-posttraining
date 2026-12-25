# Run `calib_original_seed49`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 49
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `6210e86ccb2b2cdd...`
- code version: `2f6332d-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | 0.33572 | 0.833597 | +0.4979 |
| Mean expression (exact) | -0.779331 | -0.359057 | +0.4203 |
| Expected best-of-10 activity (exact) | 1.73393 | 1.98152 | +0.2476 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.486176 | +0.0328 |
| Joint entropy (nats) | 8.11427 | 6.28135 | -1.833 |
| Effective substitutions / position | 9.18079 | 1.46843 | -7.712 |
| Expected unique mutations in 10 | 9.97672 | 9.89726 | -0.07945 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
