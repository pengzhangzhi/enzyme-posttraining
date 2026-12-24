# Run `ce_PTEN_HUMAN_hypervolume_grpo_seed44`

- objective: **hypervolume** (eta=60.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `434a0ae0b8dddf90...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.64624 | -1.23402 | +0.4122 |
| Mean expression (exact) | -2.71566 | -1.43377 | +1.282 |
| Expected best-of-10 activity (exact) | 0.824275 | 1.59367 | +0.7694 |
| Expected hypervolume of 10 (MC) | 0.647048 | 0.75868 | +0.1116 |
| Joint entropy (nats) | 8.28444 | 6.2085 | -2.076 |
| Effective substitutions / position | 9.83059 | 1.23314 | -8.597 |
| Expected unique mutations in 10 | 9.97942 | 9.89878 | -0.08064 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
