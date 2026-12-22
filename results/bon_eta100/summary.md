# Run `bon_eta100`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 2000 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `327f1b9-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.485298 | +0.4906 |
| Mean expression (exact) | -0.779331 | -0.480384 | +0.2989 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.60404 | +0.5991 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.505868 | +0.05249 |
| Joint entropy (nats) | 8.11427 | 6.14356 | -1.971 |
| Effective substitutions / position | 9.18079 | 1.27942 | -7.901 |
| Expected unique mutations in 10 | 9.97672 | 9.8893 | -0.08742 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
