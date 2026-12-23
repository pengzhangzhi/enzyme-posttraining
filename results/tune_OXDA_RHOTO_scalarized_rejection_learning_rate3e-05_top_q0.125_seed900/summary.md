# Run `tune_OXDA_RHOTO_scalarized_rejection_learning_rate3e-05_top_q0.125_seed900`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 900
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `c84565a056fcfc3b...`
- code version: `ef8011c-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -0.975887 | -0.693387 | +0.2825 |
| Mean expression (exact) | -0.779331 | -0.522747 | +0.2566 |
| Expected best-of-10 activity (exact) | 1.00491 | 1.4417 | +0.4368 |
| Expected hypervolume of 10 (MC) | 0.453381 | 0.491474 | +0.03809 |
| Joint entropy (nats) | 8.11427 | 6.809 | -1.305 |
| Effective substitutions / position | 9.18079 | 2.48892 | -6.692 |
| Expected unique mutations in 10 | 9.97672 | 9.92597 | -0.05075 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
