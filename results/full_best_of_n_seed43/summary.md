# Run `full_best_of_n_seed43`

- objective: **best_of_n** (eta=1.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 1000 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `f34cbf1-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -1.08168 | -0.1058 |
| Mean expression (exact) | -0.779331 | -0.926711 | -0.1474 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.13503 | +0.1301 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.457403 | +0.004022 |
| Joint entropy (nats) | 8.11427 | 8.00813 | -0.1061 |
| Effective substitutions / position | 9.18079 | 8.25627 | -0.9245 |
| Expected unique mutations in 10 | 9.97672 | 9.97365 | -0.003067 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
