# Run `bon_M128_eta60`

- objective: **best_of_n** (eta=60.0, N=10, M=128, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `dcc4a4e-dirty`, GPU: NVIDIA RTX A6000

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.536163 | +0.4397 |
| Mean expression (exact) | -0.779331 | -0.505094 | +0.2742 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.54932 | +0.5444 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.500029 | +0.04665 |
| Joint entropy (nats) | 8.11427 | 6.43659 | -1.678 |
| Effective substitutions / position | 9.18079 | 1.71505 | -7.466 |
| Expected unique mutations in 10 | 9.97672 | 9.90533 | -0.07138 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
