Object-to-module map for implementations/kernel-vit-ash (product Kernel-Vit-Ash/, package src/Kernel_Vit_Ash/)

Revision: research-concept-kernel-attention-shallow-vision-transformers-for-calibrated-r02.md (proposal-deliberation STATUS latest, 2026-12-09)

__implementation__ = {
    "revision": {"proposal": "research-concept-kernel-attention-shallow-vision-transformers-for-calibrated-r02.md"},
    "premises": {
        "prediction": "one of the four VolcAshDB main componentry classes (altered material, free crystal, juvenile, lithic) per particle image",
        "statisticalUnit": "the outer test fold of one repetition of sample-grouped stratified 5-fold cross-validation (5 folds x seeds 0, 1, 2 = 15 paired units)",
        "metric": "macroF1",
        "direction": "higher",
    },
}

Method package src/Kernel_Vit_Ash/ (PyTorch; one module per mathematical object; each declares __provenance__ with the sections and equations below and one test_<id> per invariant)

| # | Mathematical object | r02 | Module : callable | Invariants (tests/test_invariants.py, tests/test_synthetic.py) |
| 1 | Softmax self-attention, the baseline O(N^2 d_h) attention | 1.1, Ec. 1 | attention.py : softmax_attention | rows of the attention matrix are non-negative and sum to 1; output shape (B, h, N, d_h) |
| 2 | Kernel-smoother reading with the exponential kernel | 1.1, Ec. 2 | attention.py : kernel_smoother_attention | with kappa = exp(q.k / sqrt(d_h)) it equals Ec. 1 to float tolerance |
| 3 | Positive random features phi with u = q / d_h^(1/4), omega_r ~ N(0, I), drawn once per head and kept fixed | 1.1, Ec. 3 | random_features.py : draw_omega, positive_random_features | phi > 0 elementwise; mean of phi(q).phi(k) over independent omega draws approaches exp(q.k) (tendency, measured rate over the sweep); any numerical stabilizer is a constant shared by all keys of a head so Ec. 4 is unchanged |
| 4 | Linear (FAVOR+) attention D^-1 phi(Q)(phi(K)^T V) | 1.1, Ec. 4 | attention.py : kernel_attention | implied weights non-negative and summing to 1 per query; error against Ec. 1 decreases as m grows (tendency); equals the explicit phi(Q)phi(K)^T form (associativity) |
| 5 | Nystrom Gaussian-kernel attention over a landmark set (ablation of Ec. 3-4) | 1.1, Ec. 5 | nystrom_attention.py : nystrom_attention | exact when the landmark set is all N tokens; pseudo-inverse via torch.linalg.pinv. The bandwidth h is a required argument with no default (r02: to be taken from the SOFT text, not yet ingested); no arm of the protocol uses this module |
| 6 | Spectral-norm bound W / max(1, ||W||_2 / c), c = 0.95, on every hidden weight matrix | 1.2, Ec. 6 | spectral_norm.py : spectral_bound, SpectralBoundedLinear | ||W||_2 <= c after the map (power iteration checked against torch.linalg.matrix_norm(ord=2)); W unchanged when ||W||_2 <= c |
| 7 | Random Fourier feature GP output layer, D_L = 1024, W_L ~ N(0,1), b_L ~ U(0, 2pi) fixed, g_k = Phi(z)^T beta_k | 1.2, Ec. 7 | gp_head.py : RandomFourierFeatures, RFFGPHead.logits | W_L and b_L are buffers, never trained; Phi(z).Phi(z') approaches the Gaussian kernel as D_L grows (tendency) |
| 8 | Laplace posterior precision with one covariance shared by the K classes, p_hat = max_k p_k; sigma^2(x) = Phi^T Sigma Phi | 1.2, Ec. 8 | gp_head.py : RFFGPHead.update_precision, RFFGPHead.variance | precision symmetric positive definite; sigma^2 >= 0; sigma^2 is larger far from the training features than near them on synthetic data |
| 9 | Mean-field logit adjustment g / sqrt(1 + lambda sigma^2), lambda = pi / 8 | 1.2, Ec. 9 | gp_head.py : mean_field_probs | probabilities sum to 1; sigma^2 = 0 gives softmax(g); entropy non-decreasing in sigma^2 |
| 10 | Distillation loss (1 - alpha) CE + alpha tau^2 KL(softmax(t/tau) || softmax(s/tau)) | 1.3, Ec. 10 | distillation.py : distillation_loss | alpha = 0 gives cross-entropy; s = t gives the CE term alone; loss >= 0 |
| 11 | Affine INT8 map q = clamp(round(r/S) + Z, -128, 127), r ~ S(q - Z); the map phi of Ec. 3 stays FP16 | 1.3, Ec. 11 | quantization.py : quantize, dequantize, minmax_scale_zero_point | round trip error <= S/2 inside the range; outputs within [-128, 127]; phi excluded from quantization |
| 12 | Macro F1 over K = 4 classes | 1.3, Ec. 12 | metrics.py : macro_f1 | equals sklearn f1_score(average="macro") on synthetic labels; 1 for perfect predictions |
| 13 | Expected calibration error over M = 15 equal-width bins | 1.3, Ec. 13 | metrics.py : expected_calibration_error | 0 for a perfectly calibrated synthetic predictor; in [0, 1] |
| 14 | OOD AUROC named by H2 (score: maximum softmax probability for softmax heads, predictive variance for GP heads, per the protocol) | 1.4, Ec. 15 | metrics.py : ood_auroc | 0.5 for indistinguishable scores, 1 for separated scores |
| 15 | Formal hypotheses H1, H2, H3 as the inequalities stated (thresholds 0.90, 0.03, 5e6; ECE and AUROC direction with drop <= 0.01; INT8 drop <= 0.01) | 1.4, Ec. 14-16 | hypotheses.py : h1_holds, h2_holds, h3_holds | each predicate is true on a measurement that meets every inequality and false when any one fails; it applies no statistical test (the test lives in the benchmark) |
| 16 | The student: 224 px input, 8 px patches (N = 785 with the class token), d = 192, 4 blocks, 3 heads (d_h = 64), m = 64, MLP ratio 4, |theta| <= 5e6 | 1, 1.1-1.2 (Ec. 1, 4, 6, 7-9) | student.py : KernelViTStudent(attention="kernel"|"softmax", m, spectral_bound, gp_head, patch) | parameter count <= 5e6 for every arm configuration; token count 785 at 8 px and 197 at 16 px; it calls modules 1-9 and reimplements none of them |

Arm configurations of student.py the protocol needs (flags only, no new mathematics): distilled kernel m64 + SNGP (E1, E4, E5); undistilled kernel m64 with softmax head (E4 softmax head, E6); undistilled SNGP; softmax-attention student (E6); spectral-bound only and GP head only (E4 secondary); kernel m in {16, 32, 128} (E6 secondary); 16 px patch variant (E3 attention share).

Benchmark package src/Kernel_Vit_Ash_Benchmark/ (harness; no __provenance__; written by `materialize --stage harness` once probe asks for the comparison, plus a hand-authored wiring.py)
- data: download the VolcAshDB 2025 figshare release (doi 10.6084/m9.figshare.c.7644656, CC-BY-4.0) inside the job, verify every file by the MD5 figshare publishes, regenerate labels with the logic of scripts/volcashdb_labels.py (9,087 labelled images, 22 samples, -EXP samples excluded), and apply the committed split assignment datasets/volcashdb-2025/splits.json version 1 (vendored into the target and checked by its sha256); alpha-mask background set to white; augmentation on training folds only.
- splits: outer sample-grouped stratified 5-fold, seeds 0, 1, 2; inner sample-grouped 15 percent hold-out for early stopping, temperature fitting and INT8 calibration.
- training: AdamW, weight decay 0.05, cosine schedule with 5 warm-up epochs, 30-epoch budget with patience 5 on inner macro F1, per-epoch checkpoint and FORGE_SESSION_DEADLINE stop with partial.json.
- comparison arms and post-hoc: temperature scaling (E4), INT8 export and calibration (E5), corrected repeated k-fold t-test, Friedman with Holm, Holm-Bonferroni families.

Baselines (prior work, used as published, never edited; each through paper-replicator: published code first, pinned and audited, REPLICATION.md)
- ViT-B/16 teacher, which is also the Benet et al. 2024 reproduction (lr 3e-5, batch 16): timm ImageNet weights, pinned timm version; paper-replicator audits it against Benet et al. 2024 (ingested: guidance/reference-papers/benet2024-ash-ml-gcubed).
- DeiT-Tiny (ingested: guidance/reference-papers/touvron2020-deit), TinyViT-5M, MobileNetV4-Conv-Small, MobileViTv2-0.5 (these three not yet ingested; paper-replicator needs them under guidance/ before it starts): timm ImageNet weights, pinned timm version, shared fine-tuning recipe.

Premises recorded beside the map (design notes, not code yet)
- P1 Data are fetched by the remote job from the public figshare record and checked by MD5; no workspace datasets/ path is read at run time.
- P2 The proof of concept (one outer fold, one seed: teacher, distilled student, DeiT-Tiny) fits at most 5 hours on a Kaggle T4.
- P3 PyTorch for the method from the first module (no numpy stage), timm for every baseline.
- P4 Protocol binding: experiments-kernel-vit-ash-protocol-v01.md is current; the accepted campaign plan v02 (9 primary arms, MobileViT-XS and EfficientFormerV2-S0 dropped) applies once v02 is published; experimental-implementation adds its own "experiments" key to the revision mapping.
- P5 Departures of scripts/train_step_bench.py that the modules do not inherit: it used torch spectral_norm (divides by ||W||_2 always, c = 1) where Ec. 6 bounds at c = 0.95 only when exceeded; and its phi subtracts a per-key maximum, which rescales each key differently and biases Ec. 4. The modules implement Ec. 6 and Ec. 3-4 as r02 states them.
- P6 Ec. 5 (Nystrom) is implemented for fidelity with its bandwidth as a required argument; no protocol arm uses it and no default bandwidth is chosen until the SOFT text is ingested.
- P7 Suite seed 0 (the protocol's first seed).
