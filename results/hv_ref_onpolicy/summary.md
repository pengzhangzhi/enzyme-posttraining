# Run `hv_ref_onpolicy`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `dd93df4`, GPU: NVIDIA RTX 5000 Ada Generation

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.53905 | +0.4368 |
| Mean expression (exact) | -0.779331 | -0.291854 | +0.4875 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.55111 | +0.5462 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.513088 | +0.05971 |
| Joint entropy (nats) | 8.11427 | 6.39431 | -1.72 |
| Effective substitutions / position | 9.18079 | 1.64404 | -7.537 |
| Expected unique mutations in 10 | 9.97672 | 9.9025 | -0.07422 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
