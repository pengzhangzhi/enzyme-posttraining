# Run `bon_wpure_seed45`

- objective: **best_of_n** (eta=20.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 45
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `0425fc6-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.44143 | +0.5345 |
| Mean expression (exact) | -0.779331 | -0.402169 | +0.3772 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.57522 | +0.5703 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.503538 | +0.05016 |
| Joint entropy (nats) | 8.11427 | 6.64184 | -1.472 |
| Effective substitutions / position | 9.18079 | 2.10578 | -7.075 |
| Expected unique mutations in 10 | 9.97672 | 9.91522 | -0.0615 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
