# Run `hv_ref_fixed`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `bbf19fb-dirty`, GPU: NVIDIA RTX 5000 Ada Generation

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.425287 | +0.5506 |
| Mean expression (exact) | -0.779331 | -0.200636 | +0.5787 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.52244 | +0.5175 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.508192 | +0.05481 |
| Joint entropy (nats) | 8.11427 | 6.2769 | -1.837 |
| Effective substitutions / position | 9.18079 | 1.46192 | -7.719 |
| Expected unique mutations in 10 | 9.97672 | 9.89618 | -0.08053 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
