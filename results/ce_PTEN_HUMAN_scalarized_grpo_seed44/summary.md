# Run `ce_PTEN_HUMAN_scalarized_grpo_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `434a0ae0b8dddf90...`
- code version: `52d1781-dirty`, GPU: NVIDIA H200

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.64624 | -0.766729 | +0.8795 |
| Mean expression (exact) | -2.71566 | -0.507646 | +2.208 |
| Expected best-of-10 activity (exact) | 0.824275 | 1.39802 | +0.5737 |
| Expected hypervolume of 10 (MC) | 0.647048 | 0.725481 | +0.07843 |
| Joint entropy (nats) | 8.28444 | 6.09906 | -2.185 |
| Effective substitutions / position | 9.83059 | 1.10531 | -8.725 |
| Expected unique mutations in 10 | 9.97942 | 9.89365 | -0.08578 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
