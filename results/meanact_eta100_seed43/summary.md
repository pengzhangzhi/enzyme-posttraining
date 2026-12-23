# Run `meanact_eta100_seed43`

- objective: **mean_activity** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `a1cd4a2-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.27 | +0.7059 |
| Mean expression (exact) | -0.779331 | -0.351646 | +0.4277 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.36073 | +0.3558 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.486157 | +0.03278 |
| Joint entropy (nats) | 8.11427 | 6.3252 | -1.789 |
| Effective substitutions / position | 9.18079 | 1.53426 | -7.647 |
| Expected unique mutations in 10 | 9.97672 | 9.89936 | -0.07735 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
