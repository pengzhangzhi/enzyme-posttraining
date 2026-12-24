# Run `ce_CP2C9_HUMAN_best_of_n_grpo_n1_seed43`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 43
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `dfad27d54e550614...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.73318 | -2.4649 | +0.2683 |
| Mean expression (exact) | -2.00704 | -2.02875 | -0.02171 |
| Expected best-of-10 activity (exact) | 2.6359 | 3.62575 | +0.9898 |
| Expected hypervolume of 10 (MC) | 0.688119 | 0.728972 | +0.04085 |
| Joint entropy (nats) | 8.11032 | 6.63407 | -1.476 |
| Effective substitutions / position | 6.79317 | 1.55219 | -5.241 |
| Expected unique mutations in 10 | 9.97647 | 9.92591 | -0.05056 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
