# Run `pref_eta100`

- objective: **preference_best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `66c0157-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.489298 | +0.4866 |
| Mean expression (exact) | -0.779331 | -0.235641 | +0.5437 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.56045 | +0.5555 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.510912 | +0.05753 |
| Joint entropy (nats) | 8.11427 | 6.45656 | -1.658 |
| Effective substitutions / position | 9.18079 | 1.74964 | -7.431 |
| Expected unique mutations in 10 | 9.97672 | 9.90605 | -0.07067 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
