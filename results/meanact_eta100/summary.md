# Run `meanact_eta100`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `3d66226-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.28856 | +0.6873 |
| Mean expression (exact) | -0.779331 | -0.395237 | +0.3841 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.38054 | +0.3756 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.485903 | +0.03252 |
| Joint entropy (nats) | 8.11427 | 6.30262 | -1.812 |
| Effective substitutions / position | 9.18079 | 1.5 | -7.681 |
| Expected unique mutations in 10 | 9.97672 | 9.89821 | -0.0785 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
