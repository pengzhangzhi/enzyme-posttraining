# Run `bon_wexp`

- objective: **best_of_n** (eta=3.561, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `64e3f1c-dirty`, GPU: NVIDIA RTX A5000

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.835789 | +0.1401 |
| Mean expression (exact) | -0.779331 | -0.75801 | +0.02132 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.42001 | +0.4151 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.482685 | +0.0293 |
| Joint entropy (nats) | 8.11427 | 6.93887 | -1.175 |
| Effective substitutions / position | 9.18079 | 2.83407 | -6.347 |
| Expected unique mutations in 10 | 9.97672 | 9.92956 | -0.04716 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
