# Run `hv_eta60_seed47`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 47
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `cd24b46-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.512312 | +0.4636 |
| Mean expression (exact) | -0.779331 | -0.299804 | +0.4795 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.56903 | +0.5641 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.511899 | +0.05852 |
| Joint entropy (nats) | 8.11427 | 6.37905 | -1.735 |
| Effective substitutions / position | 9.18079 | 1.61914 | -7.562 |
| Expected unique mutations in 10 | 9.97672 | 9.90175 | -0.07496 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
