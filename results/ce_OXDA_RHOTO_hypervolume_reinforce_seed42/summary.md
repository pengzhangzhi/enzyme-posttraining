# Run `ce_OXDA_RHOTO_hypervolume_reinforce_seed42`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.557487 | +0.4184 |
| Mean expression (exact) | -0.779331 | -0.316752 | +0.4626 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.53632 | +0.5314 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.512596 | +0.05922 |
| Joint entropy (nats) | 8.11427 | 6.38134 | -1.733 |
| Effective substitutions / position | 9.18079 | 1.62286 | -7.558 |
| Expected unique mutations in 10 | 9.97672 | 9.90252 | -0.0742 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
