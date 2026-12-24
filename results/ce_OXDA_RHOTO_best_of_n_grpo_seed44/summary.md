# Run `ce_OXDA_RHOTO_best_of_n_grpo_seed44`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.679363 | +0.2965 |
| Mean expression (exact) | -0.779331 | -0.76317 | +0.01616 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.55903 | +0.5541 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.493841 | +0.04046 |
| Joint entropy (nats) | 8.11427 | 6.43009 | -1.684 |
| Effective substitutions / position | 9.18079 | 1.70392 | -7.477 |
| Expected unique mutations in 10 | 9.97672 | 9.90565 | -0.07107 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
