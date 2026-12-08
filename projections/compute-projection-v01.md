# Compute projection for experiments protocol v01

Projection of the training cost of `experiments/experiments-kernel-vit-ash-protocol-v01.md`
(E1-E6) on VolcAshDB, made on 2026-12-08 before any run. Nothing was launched.

This is **not** the official timing probe (`Results/timing.json`, skill
`remote-parallelism`): that one times a real epoch of the proof-of-concept code on
the target's own interpreter and does not exist until `/proposal-implementation`
writes that code. This projection times one training step of each architecture on
random tensors and scales it to the protocol, so the PoC can be sized now.

## How it was measured

- Script: `scripts/train_step_bench.py` (forward + backward + AdamW step, random
  224 x 224 inputs, random weights, fp32, no data loading, 3 warm-up and 8 timed steps).
- Raw output: `projections/train-step-bench-local-igpu.json`.
- Hardware: local AMD Radeon 890M iGPU (ROCm build of torch 2.14), timm 1.0.31.
- Student: written from proposal r02 (d = 192, 4 blocks, 3 heads, 8-px patches, 785
  tokens, FAVOR+ positive random features m = 64, spectral norm, RFF-GP head D_L = 1024);
  1.97 M parameters. Baselines: timm architectures named in the protocol.
- Caveats: a concurrent 5.8 GB download may have slowed the measurement slightly;
  no data-loading cost and no mixed precision are included; kernel m = 32 is
  interpolated between m = 16 and m = 64, not measured.

## Scaling assumptions (from the protocol)

- Images per outer fold: 9,087 labelled particles x 0.8 (outer train) x 0.85 (inner train)
  = 6,179 train and 1,090 inner validation; validation is counted at one third of a train step.
  Only 9,087 of the 11,808 VolcAshDB images carry a main class: the 2,721 particles of the
  29 laboratory (`-EXP`) samples have none (see `datasets/volcashdb-2025/qc.json`).
- 30 epochs per arm (upper bound: early stopping with patience 5 can only shorten it).
- 15 paired units (5 sample-grouped folds x seeds 0, 1, 2).
- 18 trained arms per unit: E1 teacher and distilled student; the 7 E2 baselines
  (the Benet ViT-B/16 reproduction counted separately from the teacher); 4 E4 heads
  on the undistilled student; the 5 E6 attention variants. E3 and E5 train nothing.

## Measured throughput and projected cost (local iGPU)

Per-epoch and per-run times below are for the full 11,808-image count (8,029 train);
multiply by 0.77 for the 9,087 labelled particles. The totals table is already scaled.

| Exp. | Arm | img/s | min/epoch | h per run (30 epochs) |
| --- | --- | ---: | ---: | ---: |
| E1 | ViT-B/16 teacher (batch 16) | 10.0 | 14.2 | 7.1 |
| E1 | Student m64 SNGP + distillation | 19.3 | 7.3 | 3.7 |
| E2 | DeiT-Tiny | 104.9 | 1.4 | 0.7 |
| E2 | TinyViT-5M | 54.8 | 2.6 | 1.3 |
| E2 | MobileNetV4-Conv-Small | 230.3 | 0.6 | 0.3 |
| E2 | MobileViT-XS | 48.9 | 2.9 | 1.4 |
| E2 | MobileViTv2-0.5 | 83.0 | 1.7 | 0.9 |
| E2 | EfficientFormerV2-S0 | 79.9 | 1.8 | 0.9 |
| E2 | Benet ViT-B/16 reproduction | 10.0 | 14.2 | 7.1 |
| E4 | 4 heads on the student (each) | 67.0 | 2.1 | 1.1 |
| E6 | Softmax-attention student | 48.4 | 2.9 | 1.5 |
| E6 | Kernel m16 / m32 / m64 / m128 | 82.9 / 75.0 / 67.0 / 57.6 | 1.7-2.5 | 0.9-1.2 |

| Scope | Local iGPU hours (upper bound) |
| --- | ---: |
| One unit, all 18 arms | 25.5 |
| Full campaign, 15 units | 382 |
| of which E1 / E2 / E4 / E6 | 124 / 145 / 48 / 64 (33 / 38 / 13 / 17 %) |
| PoC: 1 fold, 1 seed, teacher + student + DeiT-Tiny | 8.8 |

## What follows for placement

- Every arm exceeds 20 minutes locally, so by the workspace rule every run goes to
  Kaggle or Colab, as the protocol already states.
- The protocol caps the PoC at 5 hours on a Kaggle GPU. That holds only if the Kaggle
  GPU (with mixed precision) is at least 1.8 times faster than this iGPU in fp32. It
  is plausible but unmeasured: the official timing probe on Kaggle decides it.
- The two ViT-B/16 runs are 43 % of the campaign. Sharing one fine-tuned ViT-B/16 per
  unit between the E1 teacher and the E2 Benet reproduction (same recipe) would cut
  the campaign by about a fifth; that is a protocol change for `/experimental-deliberation`.
- Distillation costs 3.5 times an undistilled student step because the teacher runs
  forward on every augmented batch.

## Design risk surfaced by the measurement

With 8-px patches the student processes 785 tokens against DeiT-Tiny's 197. It
trains slower than DeiT-Tiny (67 vs 105 img/s) despite having about a third of the
parameters, because the MLP and projection cost grows with the token count even
when attention is linear. E3 tests latency at equal F1 and already includes the
16-px student for latency; whether the 16-px student is also trained for F1 is a
question for the protocol before the PoC.
