# Run `ce_PTEN_HUMAN_scalarized_grpo_n1_seed44`

- objective: **scalarized** (eta=100.0, N=10, M=32, alpha=0.5)
- generator: facebook/esm2_t12_35M_UR50D, full fine-tune, B=256, lr=3e-05, AdamW(wd=0.0), 500 steps, seed 44
- reward: fold 0 of the MultiFit 2-head predictor, cached over the full 19L space
- reward table sha256: `434a0ae0b8dddf90...`
- code version: `52d1781-dirty`, GPU: NVIDIA A100-SXM4-80GB

| metric | pretrained ESM2 | after post-training | change |
|---|---|---|---|
| Mean activity (exact) | -1.64624 | -0.726942 | +0.9193 |
| Mean expression (exact) | -2.71566 | -0.502155 | +2.214 |
| Expected best-of-10 activity (exact) | 0.824275 | 1.44198 | +0.6177 |
| Expected hypervolume of 10 (MC) | 0.647048 | 0.736606 | +0.08956 |
| Joint entropy (nats) | 8.28444 | 6.08692 | -2.198 |
| Effective substitutions / position | 9.83059 | 1.09197 | -8.739 |
| Expected unique mutations in 10 | 9.97942 | 9.89292 | -0.0865 |

All "exact" metrics are computed by enumerating the full 19L mutation distribution, not by sampling.

> These are **predictor** rewards, not measured biological fitness.  A higher training-predictor reward does not establish higher true fitness.
