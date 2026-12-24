# Run `ce_CP2C9_HUMAN_best_of_n_rejection_seed42`

- objective: **best_of_n** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=1e-05, AdamW(wd=0.0), 500 steps, seed 42
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `dfad27d54e550614...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -2.73318 | -2.05238 | +0.6808 |
| Mean expression (exact) | -2.00704 | -1.73049 | +0.2766 |
| Expected best-of-10 activity (exact) | 2.6359 | 3.53895 | +0.903 |
| Expected hypervolume of 10 (MC) | 0.688119 | 0.72511 | +0.03699 |
| Joint entropy (nats) | 8.11032 | 7.15628 | -0.954 |
| Effective substitutions / position | 6.79317 | 2.61661 | -4.177 |
| Expected unique mutations in 10 | 9.97647 | 9.94541 | -0.03106 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
