# Run `bon_wpure`

- objective: **best_of_n** (eta=20.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `55df42b-dirty`, GPU: NVIDIA RTX A5000

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.434615 | +0.5413 |
| Mean expression (exact) | -0.779331 | -0.369467 | +0.4099 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.57547 | +0.5706 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.50187 | +0.04849 |
| Joint entropy (nats) | 8.11427 | 6.67637 | -1.438 |
| Effective substitutions / position | 9.18079 | 2.17975 | -7.001 |
| Expected unique mutations in 10 | 9.97672 | 9.91713 | -0.05959 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
