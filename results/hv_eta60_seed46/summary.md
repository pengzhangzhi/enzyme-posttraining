# Run `hv_eta60_seed46`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 46
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `cd24b46-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.542411 | +0.4335 |
| Mean expression (exact) | -0.779331 | -0.331673 | +0.4477 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.52761 | +0.5227 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.510161 | +0.05678 |
| Joint entropy (nats) | 8.11427 | 6.42254 | -1.692 |
| Effective substitutions / position | 9.18079 | 1.69111 | -7.49 |
| Expected unique mutations in 10 | 9.97672 | 9.90358 | -0.07314 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
