# Run `bon_eta100_seed44`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `3d66226-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.495109 | +0.4808 |
| Mean expression (exact) | -0.779331 | -0.44793 | +0.3314 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.55784 | +0.5529 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.499903 | +0.04652 |
| Joint entropy (nats) | 8.11427 | 6.50506 | -1.609 |
| Effective substitutions / position | 9.18079 | 1.83659 | -7.344 |
| Expected unique mutations in 10 | 9.97672 | 9.9086 | -0.06812 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
