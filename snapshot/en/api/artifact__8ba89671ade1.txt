<!-- proposal-workspace:artifact:v1 -->
# Kernel ViT ash protocol

## Experiments for a calibrated shallow kernel-attention vision transformer that classifies volcanic ash particles on edge hardware

Kernel ViT ash protocol. Experiments for a calibrated shallow kernel-attention vision transformer that classifies volcanic ash particles on edge hardware. The plan measures accuracy, calibration and latency on a Raspberry Pi 5. The plan tests the three formal hypotheses of the managed proposal research-concept-kernel-attention-shallow-vision-transformers-for-calibrated-r02 (Ec. 14, Ec. 15 and Ec. 16) and answers the three judge-reviewer requests recorded for that revision: latency at equal macro F1 against standard lightweight models, the lightweight baselines of the SOTA pool, and calibration arms beyond a plain softmax. This document plans work; it reports no result.

**Dataset:** VolcAshDB 2025 (Benet et al., Scientific Data 2025; figshare collection doi 10.6084/m9.figshare.c.7644656, CC-BY-4.0), 9,087 labelled optical particle images of the 11,808 it ships, from 22 samples and 10 volcanoes in four classes (altered material 3,615, lithic 2,737, juvenile 1,870, free crystal 865); the 2,721 particles of the 29 laboratory -EXP samples carry no main class and are excluded; primary split sample-grouped stratified 5-fold cross-validation as prepared in datasets/volcashdb-2025/splits.json (version 1, seeds 0, 1 and 2), secondary split the random particle-level 80/20 split of Benet et al. 2024 for the teacher and the student only.

**Validation scheme:** corrected repeated k-fold t-test (Nadeau and Bengio 2003; Bouckaert and Frank 2004) for paired two-model comparisons and Friedman test with Holm post-hoc for three or more arms, over sample-grouped stratified 5-fold cross-validation with 3 repetitions, seeds 0, 1 and 2 reshuffling the group assignment and the initialization, giving 15 paired units; Holm-Bonferroni correction across each confirmatory family; alpha 0.05.

### Design decisions shared by every experiment

- Why a sample-grouped split. Benet et al. 2024 split VolcAshDB at random by particle, so particles of one sample sit on both sides of the split and a model can learn the sample rather than the particle type. The primary split groups by sample (StratifiedGroupKFold, group = sample identifier, stratified on the four classes) so that no sample appears in both training and test. The random 80/20 particle split is kept as a secondary report only, one run each of the teacher and the student, so the numbers stay comparable with Benet et al. 2024; it is never used for a hypothesis verdict.
- Inner validation. Inside each outer training fold, one sample-grouped inner split of 15 percent of the training samples is held out for early stopping, temperature fitting and quantization calibration. The outer test fold is never seen by any fitting step.
- Augmentation. Training folds only: rotation, translation, flips, Gaussian noise and blur as in Benet et al. 2024; never applied to validation or test images.
- Equal budget. Every arm, baselines included, trains with the same epoch budget and the same augmentation, so a comparison compares methods, not budgets.
- Hyperparameter search. Not worthwhile for this plan: every baseline has a published fine-tuning recipe, the student settings follow the proposal, and a nested search over nine primary arms and 15 units would multiply the campaign cost without a hypothesis that needs it. The settings are fixed in the parameters table below and are the same for every arm where they apply.
- The Colombian part of the proposal is outside this plan: VolcAshDB holds no Colombian sample, so no experiment here can sustain a claim about Colombian ash. Ec. 16 itself (the INT8 margin on VolcAshDB) is tested by E5.
- Arms and units. Nine primary arms run on every unit: ViT-B/16, the distilled student (m = 64, SNGP), DeiT-Tiny, TinyViT-5M, MobileNetV4-Conv-Small, MobileViTv2-0.5, the undistilled kernel student at m = 64, the undistilled SNGP student, and the softmax-attention student. Primary units: 15 (5 folds x seeds 0, 1, 2), the statistical design unchanged; 10 units remain the fallback if the measured quota does not fit. One ViT-B/16 per unit is both the E1 teacher and the E2 Benet et al. 2024 reproduction (same architecture and recipe). The E4 softmax head shares the E6 undistilled kernel m = 64 run; temperature scaling is post-hoc and trains nothing.
- Secondary ablations. Spectral normalization only, the Gaussian-process head only, and m in {16, 32, 128} run on 5 units (seed 0). They decompose effects and test no hypothesis; they are reported with confidence intervals, with Page's trend test over m on those 5 units.
- Campaign cost. From projections/compute-projection-v01.md (local iGPU, fp32, 9,087 images): 162 runs and 230 iGPU hours with 15 primary units, 117 runs and 162 iGPU hours with the 10-unit fallback, against 270 runs and 382 iGPU hours for protocol v01. With an unmeasured T4/iGPU factor s of 1.5, 3 or 5, the 15-unit campaign needs 153, 77 or 46 T4-GPU hours.
- Placement. A proof of concept of one outer fold and one seed runs the teacher, then the distilled student, on one GPU of a Kaggle T4 x2 session and DeiT-Tiny on the second GPU, designed to fit within 5 hours; the projection gives 5.5, 2.8 or 1.7 hours for s of 1.5, 3 or 5, so the Kaggle rehearsal measures s with the official timing probe before the proof of concept is launched. Every full-campaign run exceeds 20 minutes locally and runs on the cloud: Kaggle, on two validated accounts with 9-hour sessions and a weekly quota assumed at 30 hours per account (to confirm), two runs per T4 x2 session, one per GPU, about 1.3, 0.6 or 0.4 weeks for s of 1.5, 3 or 5; Colab Pro, about 100 compute units a month, serves a separate campaign (secondary ablations or the proof of concept), since one campaign never mixes services. Latency (E3) runs on a physical Raspberry Pi 5.
- Data access. Remote jobs download VolcAshDB from its public figshare record and verify each file's MD5 before use; the dataset is not re-hosted. Labels are regenerated by scripts/volcashdb_labels.py.

| Parameter | Value | Source |
| --- | --- | --- |
| Input | 224 x 224 RGB, background outside the particle alpha mask set to white | Benet et al. 2024 |
| Student | embedding width 192, 4 blocks, 3 heads, 8-pixel patches (785 tokens with the class token), positive random features m = 64, spectral norm bound c = 0.95, random Fourier features D_L = 1024 | proposal r02 (Ec. 1 to Ec. 9) |
| Teacher | ViT-B/16 pretrained on ImageNet, fine-tuned on each outer training fold; the same run is the E2 Benet et al. 2024 reproduction | proposal r02, Benet et al. 2024 |
| Optimizer | AdamW, weight decay 0.05, cosine schedule, 5 warm-up epochs | timm recipes |
| Learning rate | 3e-5 for pretrained arms, 1e-3 for the student from random initialization | Benet et al. 2024, DeiT |
| Batch size | 64 (16 for the teacher) | Benet et al. 2024 |
| Epoch budget | 30 for every arm, early stopping on inner-validation macro F1 with patience 5 | equal-budget rule |
| Distillation | alpha 0.5, tau 4 (Ec. 10) | Hinton et al. 2015 |
| Seeds | 0, 1, 2 | validation scheme |
| ECE bins | 15 equal-width bins | Guo et al. 2017 |
| Quantization | static INT8 per-tensor for linear layers with min-max calibration on 512 inner-validation images; kernel map in FP16 (Ec. 11) | ONNX Runtime and Optimum |
| Latency | batch 1, 4 threads, 10 warm-up runs, 100 timed runs, 10 process restarts | Arm executorch model page |

### Experiment [exp:E1] — Distilled kernel student against its teacher (H1)

- Claim: H1 of the proposal [claims:14], with the distillation loss [claims:10] and macro F1 [claims:12].
- Hypothesis: the distilled kernel-attention student with at most 5 million parameters loses at most 0.03 macro F1 against the ViT-B/16 teacher, and its macro F1 is at least 0.90.
- Variables: independent, the model (student, teacher); dependent, macro F1; controlled, split, seeds, augmentation, epoch budget.
- Data and splits: the sample-grouped primary split; the Benet 80/20 split as a secondary report, one run each of the teacher and the student.
- Protocol: train the teacher on each outer training fold, distil the student from it on the same fold, evaluate both on the outer test fold, 15 paired units; the teacher run of each unit is also the E2 Benet et al. 2024 reproduction.
- **Success criterion:** the upper bound of the one-sided 95 percent confidence interval of the teacher-minus-student macro F1 difference from the corrected repeated k-fold t-test lies at or below 0.03, the mean student macro F1 over the 15 units is at least 0.90, and the student parameter count is at most 5 million.
- Priority: core. Estimated cost: 32 of the campaign's 162 runs (teacher and distilled student on 15 units, plus one 80/20 run each); the teacher dominates. Campaign hours are stated in the design decisions.
- Performance measures: macro F1 (primary, Ec. 12, the measure H1 states); per-class F1 and balanced accuracy (secondary, read because the class proportions differ by volcano); parameter count and multiply-accumulates (secondary, the size half of H1).
- Hypothesis matrix: supported when all three conditions of the criterion hold under the declared test; partially supported when the non-inferiority margin holds but the 0.90 floor does not, or the reverse; not supported when the test runs and the margin bound exceeds 0.03 and the floor fails; inconclusive when the confidence interval spans 0.03 or fewer than 15 units finish.
- Novelty claim: a four-block kernel-attention student keeps the teacher's componentry accuracy at a fraction of its size; justified by the student-versus-teacher non-inferiority comparison on macro F1 under the corrected t-test.
- Qualitative analysis: attention maps of the student and the teacher on representative particles of each class, read at the last block; confusion matrices per model.
- Discussion type: comparative, cost.

Expected report for E1:

![E1 attention maps of student and teacher at the last block on two particles per class chosen at random with seed 0](figures/e1-attention-maps.png)

![E1 latent space of the student class token before the head, UMAP seed 0, outer test folds](figures/e1-latent-umap.png)

![E1 convergence curves, loss and inner-validation macro F1 per epoch, mean and sd across seeds, with the cross-entropy and distillation terms of Ec. 10 drawn separately](figures/e1-convergence.png)

| Comparison | Test | Statistic | Raw p | Adjusted p | Correction | Effect size | CI | n | alpha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| teacher minus student macro F1 | | | | | | | | | |

| Model | Macro F1 mean | Macro F1 sd | Balanced accuracy | Parameters | MACs |
| --- | --- | --- | --- | --- | --- |
| Teacher ViT-B/16 | | | | | |
| Student kernel ViT | | | | | |

### Experiment [exp:E2] — Student against the lightweight baselines

- Claim: judge-reviewer request on lightweight baselines, read against the accuracy-per-parameter problem of the proposal [claims:12].
- Hypothesis: at an equal epoch budget the student's macro F1 is not lower than that of the lightweight baselines of similar size.
- Variables: independent, the model (student, DeiT-Tiny, TinyViT-5M, MobileNetV4-Conv-Small, MobileViTv2-0.5, the Benet et al. 2024 ViT reproduction, which is the E1 teacher run); dependent, macro F1; controlled, split, seeds, augmentation, epoch budget, input resolution.
- Data and splits: the sample-grouped primary split.
- Protocol: fine-tune each pretrained baseline from its timm ImageNet weights with the shared recipe on each outer training fold; evaluate on the outer test fold; rank the arms per unit. The student and the Benet et al. 2024 ViT reproduction are the E1 runs of the same unit, not trained again.
- **Success criterion:** in the Friedman test followed by Holm post-hoc over the 15 units, no baseline with at most 6 million parameters ranks above the student with an adjusted p below 0.05.
- Priority: core. Estimated cost: 60 of the campaign's 162 runs (DeiT-Tiny, TinyViT-5M, MobileNetV4-Conv-Small and MobileViTv2-0.5 on 15 units), split across the two Kaggle accounts.
- Performance measures: macro F1 (primary); parameter count and MACs (secondary, the accuracy-per-parameter axis); per-class F1 (secondary).
- Hypothesis matrix: supported when no baseline of at most 6 million parameters ranks above the student under the adjusted test; partially supported when only baselines larger than the student rank above it; not supported when a baseline of comparable size ranks above the student under the adjusted test; inconclusive when the Friedman test does not reject and the critical-difference diagram links all arms.
- Novelty claim: kernel attention plus distillation is competitive on accuracy per parameter with current mobile CNNs and hybrids; justified by the critical-difference comparison on macro F1 against MobileNetV4 and TinyViT-5M.
- Qualitative analysis: the curated set of particles misclassified by the student but not by the best baseline, and the reverse, one panel per class.
- Discussion type: comparative, failure-analysis.

Expected report for E2:

![E2 critical-difference diagram of macro F1 ranks over the 15 units](figures/e2-critical-difference.png)

![E2 macro F1 against parameter count, one marker per arm with its sd across units](figures/e2-f1-vs-params.png)

| Comparison | Test | Statistic | Raw p | Adjusted p | Correction | Effect size | CI | n | alpha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all arms macro F1 ranks | | | | | | | | | |
| student versus each baseline | | | | | | | | | |

| Model | Macro F1 mean | Macro F1 sd | Mean rank | Parameters | MACs |
| --- | --- | --- | --- | --- | --- |
| Student kernel ViT | | | | | |
| DeiT-Tiny | | | | | |
| TinyViT-5M | | | | | |
| MobileNetV4-Conv-Small | | | | | |
| MobileViTv2-0.5 | | | | | |
| Benet 2024 ViT reproduction (E1 teacher run) | | | | | |

### Experiment [exp:E3] — Latency at equal macro F1 on a Raspberry Pi 5

- Claim: judge-reviewer request on latency at equal macro F1, with the INT8 map [claims:11]; it also measures the attention share that the proposal's cost assumption states for 8-pixel and 16-pixel patches.
- Hypothesis: among the arms whose macro F1 lies inside the student's confidence interval, the INT8 student has the lowest median latency on a Raspberry Pi 5.
- Variables: independent, the model (the E2 arms) and patch size of the student (8 or 16 pixels); dependent, median latency per image; controlled, batch 1, 4 threads, ONNX Runtime version, INT8 calibration set, board cooling.
- Data and splits: 200 fixed outer-test images of fold 0 for timing; macro F1 taken from E2.
- Protocol: export every arm to ONNX, quantize statically to INT8 with the shared calibration rule, run 10 warm-up and 100 timed runs per process, repeat for 10 process restarts; record the attention share of latency by timing the attention blocks separately.
- **Success criterion:** the upper bound of the 95 percent paired bootstrap confidence interval of the student-minus-arm median latency, with the restart as the resampling unit, lies below zero for every arm whose E2 macro F1 lies inside the student's confidence interval.
- Priority: core. Estimated cost: about 3 hours on one Raspberry Pi 5, no GPU.
- Performance measures: median latency in milliseconds (primary); p90 latency, peak memory and model file size (secondary, the deployment constraints); attention share of latency (secondary, read against the proposal's cost assumption).
- Hypothesis matrix: supported when the student's latency interval is below every equal-F1 arm; partially supported when it is below some equal-F1 arms only, or only at 8-pixel patches; not supported when an equal-F1 arm has an interval below the student's; inconclusive when no arm lies inside the student's F1 interval or the intervals overlap zero.
- Novelty claim: linear-cost kernel attention converts fewer multiply-accumulates into lower edge latency at equal accuracy; justified by the iso-F1 latency comparison against DeiT-Tiny and MobileViTv2-0.5.
- Qualitative analysis: not applicable beyond the Pareto figure, because latency has no per-sample interpretation.
- Discussion type: cost, comparative, sensitivity.

Expected report for E3:

![E3 Pareto front of macro F1 against median INT8 latency on Raspberry Pi 5 with bootstrap intervals](figures/e3-pareto.png)

![E3 attention share of latency for the student at 8-pixel and 16-pixel patches](figures/e3-attention-share.png)

| Comparison | Test | Statistic | Raw p | Adjusted p | Correction | Effect size | CI | n | alpha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| student versus each equal-F1 arm median latency | | | | | | | | | |

| Model | Median latency | p90 latency | Peak memory | File size | Attention share |
| --- | --- | --- | --- | --- | --- |
| Student 8-pixel patches | | | | | |
| Student 16-pixel patches | | | | | |
| DeiT-Tiny | | | | | |
| TinyViT-5M | | | | | |
| MobileNetV4-Conv-Small | | | | | |
| MobileViTv2-0.5 | | | | | |

### Experiment [exp:E4] — Calibration and out-of-distribution arms (H2)

- Claim: H2 of the proposal [claims:15], with the spectral-normalized hidden layers and the random Fourier feature Gaussian-process head [claims:6] [claims:7] [claims:8] [claims:9] and ECE [claims:13].
- Hypothesis: the full SNGP head lowers ECE against the softmax head, costs at most 0.01 macro F1, and raises out-of-distribution AUROC; and its ECE is not higher than that of temperature scaling. Spectral normalization only and the Gaussian-process head only are secondary ablations that decompose the effect and test no hypothesis.
- Variables: independent, the head (primary: softmax; softmax with temperature scaling fitted on inner-validation NLL; SNGP with both; secondary: spectral normalization only; Gaussian-process head only); dependent, ECE; controlled, the undistilled student backbone, split, seeds.
- Data and splits: the sample-grouped primary split for ECE, NLL and Brier; a fixed out-of-distribution set of 500 images from Leiter et al. 2026 Ukinrek SEM grains (near shift, same material, other modality) and 500 images from Endless Forams (far shift), against the outer test fold as in-distribution.
- Protocol: train each head on the same undistilled student backbone recipe per unit, the primary heads on the 15 units and the secondary heads on 5 units (seed 0); the softmax head is the E6 undistilled kernel m = 64 run and temperature scaling is fitted on it post-hoc; fit temperature only on inner validation; score out-of-distribution detection with the maximum softmax probability for softmax arms and the predictive variance for Gaussian-process arms.
- **Success criterion:** under Friedman with Holm post-hoc on ECE over the 15 units and the three primary heads, SNGP ranks below the softmax arm with an adjusted p below 0.05 and the temperature-scaling arm does not rank below SNGP with an adjusted p below 0.05; the corrected t-test interval of the softmax-minus-SNGP macro F1 difference has its upper bound at or below 0.01; and the DeLong test shows a higher AUROC for SNGP than for softmax on both out-of-distribution sets with a Holm-adjusted p below 0.05.
- Priority: core. Estimated cost: 25 of the campaign's 162 runs (undistilled SNGP on 15 units; spectral normalization only and the Gaussian-process head only on 5 units); the softmax head is counted in E6.
- Performance measures: ECE with 15 equal-width bins (primary, Ec. 13); NLL, Brier score and adaptive ECE (secondary, because ECE depends on the binning); macro F1 (secondary, the accuracy cost of H2); AUROC and FPR at 95 percent TPR (secondary, the out-of-distribution half of H2).
- Hypothesis matrix: supported when all three parts of the criterion hold; partially supported when SNGP lowers ECE against softmax but not against temperature scaling, or the AUROC part holds on one set only; not supported when SNGP does not rank below softmax on ECE under the adjusted test; inconclusive when the Friedman test does not reject or the macro F1 interval spans 0.01.
- Novelty claim: distance-aware kernel heads give calibrated and out-of-distribution-aware ash classification that a post-hoc temperature cannot; justified by the SNGP-versus-temperature-scaling comparison on ECE and AUROC.
- Secondary report: spectral normalization only and the Gaussian-process head only on 5 units (seed 0), with confidence intervals and no verdict.
- Qualitative analysis: reliability diagrams per arm; predictive-variance histograms for in-distribution and both out-of-distribution sets; the most and least confident out-of-distribution images per arm.
- Discussion type: ablation, comparative, generalization.

Expected report for E4:

![E4 reliability diagrams with 15 bins per arm on the outer test folds](figures/e4-reliability.png)

![E4 predictive variance of the SNGP head for in-distribution, Ukinrek SEM and Endless Forams images](figures/e4-variance-histograms.png)

| Comparison | Test | Statistic | Raw p | Adjusted p | Correction | Effect size | CI | n | alpha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary heads ECE ranks | | | | | | | | | |
| softmax minus SNGP macro F1 | | | | | | | | | |
| SNGP versus softmax AUROC near shift | | | | | | | | | |
| SNGP versus softmax AUROC far shift | | | | | | | | | |

| Head | ECE | Adaptive ECE | NLL | Brier | Macro F1 | AUROC near | AUROC far | FPR95 far |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Softmax | | | | | | | | |
| Softmax with temperature scaling | | | | | | | | |
| Spectral normalization only (secondary, 5 units) | | | | | | | | |
| Gaussian-process head only (secondary, 5 units) | | | | | | | | |
| SNGP | | | | | | | | |

### Experiment [exp:E5] — INT8 quantization margin (H3)

- Claim: H3 of the proposal [claims:16] with the affine INT8 map [claims:11].
- Hypothesis: static INT8 quantization of the linear layers, with the kernel map kept in FP16, lowers the student's macro F1 by at most 0.01.
- Variables: independent, numeric precision (FP32, INT8); dependent, macro F1; controlled, model weights, test images, calibration set.
- Data and splits: the outer test folds of the primary split; calibration on 512 inner-validation images per fold.
- Protocol: quantize each of the 15 trained students; predict the outer test fold with both precisions; pair predictions per image.
- **Success criterion:** the upper bound of the 95 percent paired bootstrap confidence interval of the FP32-minus-INT8 macro F1 difference, pooled over the 15 units with images resampled within units, lies at or below 0.01; McNemar on the discordant predictions is reported beside it.
- Priority: core. Estimated cost: under 1 hour on CPU.
- Performance measures: macro F1 difference (primary, Ec. 16); McNemar discordant counts and ECE difference (secondary, whether quantization changes which particles fail and how confident it is).
- Hypothesis matrix: supported when the interval upper bound is at or below 0.01; partially supported when it holds for the SNGP student but not the softmax one, or the reverse; not supported when the lower bound exceeds 0.01; inconclusive when the interval spans 0.01.
- Novelty claim: the kernel student keeps its accuracy under INT8 with the exponential map in FP16; justified by the FP32-versus-INT8 comparison on the same images.
- Qualitative analysis: the particles whose label flips under INT8, one panel per class.
- Discussion type: cost, sensitivity.

Expected report for E5:

![E5 per-class F1 for FP32 and INT8 students with bootstrap intervals](figures/e5-per-class.png)

| Comparison | Test | Statistic | Raw p | Adjusted p | Correction | Effect size | CI | n | alpha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP32 minus INT8 macro F1 | | | | | | | | | |
| FP32 versus INT8 discordant predictions | | | | | | | | | |

| Precision | Macro F1 | Macro F1 change | ECE | Flipped predictions |
| --- | --- | --- | --- | --- |
| FP32 student | | | | |
| INT8 student | | | | |

### Experiment [exp:E6] — Kernel attention ablation and random-feature count

- Claim: pillar C1 of the proposal, the kernel attention of [claims:1] [claims:2] [claims:3] [claims:4] [claims:5].
- Hypothesis: replacing softmax attention with positive random-feature attention in the same four-block student does not lower macro F1. Whether macro F1 increases with the number of random features m is a secondary ablation that tests no hypothesis.
- Variables: independent, the attention (softmax, kernel at m = 64) on the 15 primary units, and m in {16, 32, 128} as a secondary ablation on 5 units (seed 0); dependent, macro F1 and median latency; controlled, everything else in the student recipe.
- Data and splits: the sample-grouped primary split.
- Protocol: train the softmax-attention student and the kernel student at m = 64 on every unit, without distillation, so the ablation isolates attention; the kernel m = 64 run is also the E4 softmax-head arm. Train the kernel student at m in {16, 32, 128} on 5 units (seed 0) and report macro F1 over m with confidence intervals and Page's trend test over m in increasing order on those 5 units, with no verdict.
- **Success criterion:** the corrected t-test interval of the softmax-minus-kernel macro F1 difference at m = 64 over the 15 units has its upper bound at or below 0.01.
- Priority: ablation. Estimated cost: 45 of the campaign's 162 runs (softmax-attention student and kernel m = 64 on 15 units; m in {16, 32, 128} on 5 units).
- Performance measures: macro F1 (primary); median latency on the Raspberry Pi 5 (secondary, the reason to accept a kernel approximation at all).
- Hypothesis matrix: supported when the interval upper bound is at or below 0.01; partially supported does not apply, because the criterion has one part since the trend over m became a secondary ablation; not supported when the softmax student keeps a margin above 0.01; inconclusive when the interval spans 0.01.
- Novelty claim: the random-feature kernel loses no componentry accuracy against softmax in a shallow ViT; justified by this ablation, not by a baseline.
- Qualitative analysis: attention maps of the softmax and kernel students at the last block on the same particles as E1.
- Discussion type: ablation, sensitivity.

Expected report for E6:

![E6 macro F1 against random-feature count m with sd across units, softmax reference line](figures/e6-m-trend.png)

| Comparison | Test | Statistic | Raw p | Adjusted p | Correction | Effect size | CI | n | alpha |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| softmax minus kernel macro F1 | | | | | | | | | |
| macro F1 trend over m (secondary, 5 units) | | | | | | | | | |

| Attention | Macro F1 mean | Macro F1 sd | Median latency |
| --- | --- | --- | --- |
| Softmax | | | |
| Kernel m sixteen (secondary, 5 units) | | | |
| Kernel m thirty-two (secondary, 5 units) | | | |
| Kernel m sixty-four | | | |
| Kernel m one hundred twenty-eight (secondary, 5 units) | | | |

### Claims map

- H1, Ec. 14: tested by (Exp. E1) [tests:E1].
- Lightweight-baseline request: tested by (Exp. E2) [tests:E2].
- Latency at equal macro F1 request: tested by (Exp. E3) [tests:E3].
- H2, Ec. 15, and the calibration-arms request: tested by (Exp. E4) [tests:E4].
- H3, Ec. 16: tested by (Exp. E5) [tests:E5].
- Pillar C1 kernel attention: tested by (Exp. E6) [tests:E6].

### Baselines

| Baseline | Repository | Venue | Year | Why relevant |
| --- | --- | --- | --- | --- |
| DeiT-Tiny | https://github.com/facebookresearch/deit [verified: 2026-12-08] | ICML | 2021 | Standard 16-pixel ViT of about 5.7 million parameters; latency comparator |
| TinyViT-5M | https://github.com/microsoft/Cream/tree/main/TinyViT [verified: 2026-12-08] | ECCV | 2022 | Distilled small ViT, closest to pillar C3 |
| MobileNetV4 | https://huggingface.co/timm/mobilenetv4_hybrid_medium.e500_r224_in1k [verified: 2026-12-08] | ECCV | 2024 | Current mobile CNN family (timm card); the Conv-Small variant is the arm; latency comparator |
| MobileViTv2-0.5 | https://huggingface.co/timm/mobilevitv2_050.cvnets_in1k/tree/main [verified: 2026-12-08] | arXiv | 2022 | Linear separable attention, a direct competitor to pillar C1 |
| Benet 2024 ViT | https://github.com/dbenet-ntu/volcashdb_classification [verified: 2026-12-08] | G-Cubed | 2024 | Domain baseline on VolcAshDB; reproduced because no checkpoint is published; the same ViT-B/16 run is the E1 teacher |
| Performer FAVOR+ | https://github.com/google-research/google-research/tree/master/performer [verified: 2026-12-08] | ICLR | 2021 | Source of the positive random-feature attention in E6 |
| SOFT | https://github.com/fudan-zvg/SOFT [verified: 2026-12-08] | IJCV | 2024 | Gaussian-kernel softmax-free attention, related kernel design |
| SNGP | https://github.com/google/uncertainty-baselines [verified: 2026-12-08] | JMLR | 2023 | Source of the spectral-normalized Gaussian-process head in E4 |
| Temperature scaling | https://github.com/gpleiss/temperature_scaling [verified: 2026-12-08] | ICML | 2017 | Post-hoc calibration arm in E4 |

### Web evidence

- Benet et al. 2024 random 80/20 particle split and single ViT run: local ingestion guidance/reference-papers/benet2024-ash-ml-gcubed; archive https://zenodo.org/doi/10.5281/zenodo.10409409 [verified: 2026-12-08].
- ECE with 15 bins and temperature fitted on validation NLL: https://ar5iv.labs.arxiv.org/html/1706.04599 [verified: 2026-12-08].
- Binning sensitivity of ECE: https://arxiv.org/abs/2203.08958 [verified: 2026-12-08].
- Out-of-distribution metrics AUROC and FPR95: https://arxiv.org/abs/2306.09301 [verified: 2026-12-08].
- Corrected repeated k-fold t-test: https://cran.r-project.org/web/packages/correctR/vignettes/correctR.html [verified: 2026-12-08].
- Friedman with post-hoc and critical-difference diagrams: https://www.jmlr.org/papers/v7/demsar06a.html [verified: 2026-12-08].
- Bayesian signed-rank with ROPE, optional complement: https://www.jmlr.org/papers/v18/16-305.html [verified: 2026-12-08].
- McNemar and the 5x2cv test: https://web.engr.oregonstate.edu/~tgd/publications/dietterich-approximate-statistical-tests-nc1998.pdf [verified: 2026-12-08].
- Seed variance in paired comparisons: https://proceedings.mlr.press/v227/bosma24a.html [verified: 2026-12-08].
- Raspberry Pi 5 INT8 benchmarking with warm-up and timed runs: https://developer.arm.com/ai/models/hugging-face/Arm/vit-base-int8-xnnpack-executorch/vit-base-int8-pte [verified: 2026-12-08].
- ONNX Runtime static INT8 quantization: https://huggingface.co/docs/optimum/onnxruntime/usage_guides/quantization [verified: 2026-12-08].
- Out-of-distribution sources: https://zenodo.org/records/18225618 [verified: 2026-12-08] and https://zenodo.org/records/3996436 [verified: 2026-12-08].
- DeLong test for correlated AUCs: source not searched in this run, citation owed [pending-verification].

### Threats to validity

- No Colombian sample: every verdict holds for VolcAshDB volcanoes only; the title's Colombian scope rests on a later data collection.
- Two acquisition setups are mixed inside folds; the laboratory -EXP samples are excluded because they carry no main class; a setup-held-out split is left out (below), so setup shift is not measured.
- Small groups: Toba has 34 labelled particles, so some folds may hold few samples of a class; stratification is on classes, not on volcanoes.
- The preparation's quality check returns warn: class imbalance above 3:1 and one single-class sample.
- Secondary ablations run on 5 units only, so they carry confidence intervals and no hypothesis verdict.
- The Raspberry Pi 5 must be available with active cooling; thermal throttling is controlled by the restart protocol but not measured.
- The out-of-distribution sets differ in modality (SEM) or material (foraminifera), so AUROC there measures covariate and semantic shift together.
- The Benet 2024 ViT is reproduced from the paper and its repository, not from a released checkpoint.

### Left out deliberately

- Leave-one-volcano-out and setup-held-out splits: they answer generalization to unseen eruptions, which the proposal does not claim; they cost 10 times a fold sweep.
- A nested hyperparameter search: not worthwhile, as argued above.
- Feature-based classifiers such as the XGBoost of Benet et al. 2024: they need the 33 hand-crafted features at inference, which the edge pipeline does not compute.
- Smartphone deployment: the proposal names smartphones, but this plan measures one embedded board only.
- MobileViT-XS (https://github.com/apple/ml-cvnets [verified: 2026-12-08], ICLR 2022): MobileViTv2-0.5, same family, supersedes it and is the linear-attention competitor of pillar C1.
- EfficientFormerV2-S0 (https://github.com/snap-research/efficientformer [verified: 2026-12-08], ICCV 2023): a hybrid already covered by TinyViT-5M and MobileNetV4; no claim depends on it.
- A separate Benet et al. 2024 ViT run: it has the same architecture and recipe as the teacher, so one ViT-B/16 per unit serves both.

## Reference Sources

### guidance/data-paper/volcashdb-2025/volcashdb-2025.md

\# VolcAshDB 2025 dataset card

Dataset guidance for the experiments protocol, summarized in our own words from the ingested data descriptor (Benet et al., Scientific Data 12:681, 2025, doi 10.1038/s41597-025-04942-9; full ingestion in guidance/reference-papers/benet2025-volcashdb-dataset/). It bounds what the experiments may claim.

\## What the data is

- 11,808 individual volcanic ash particle images from 53 samples across 13 volcanoes (25 eruptions), plus 33 hand-crafted features per particle (shape, texture, color).
- Images are binocular, multi-focus fused optical microscope scans on a white background, from two setups (a Leica scanning stage in Singapore and a Keyence VHX-7000 in Paris), segmented per particle with FastSAM and color-normalized on the background.
- Grain size: the coarsest available sieve fraction of each sample (between 0.125 mm and 1 mm meshes).
- Labels come from expert visual inspection into four main types: free crystal, altered material, juvenile and lithic, with finer sub-type codes in each label.
- Three sample families are experimentally modified ash (Etna, Stromboli, Vesuvius) produced by crushing and lab alteration; the rest are natural eruption deposits.
- Class proportions differ strongly by volcano; Toba has only 40 particles and Marapi 2,776.

\## Access and license

- Repository: figshare collection doi 10.6084/m9.figshare.c.7644656, bulk download of the particle image folder and the feature spreadsheet.
- Dataset license recorded in datasets/registry.json as CC-BY-4.0 (attribution). The article text itself is CC BY-NC-ND 4.0 and is not redistributed.

\## What the data can and cannot support

- It supports particle-level four-class classification and calibration studies, with grouping by sample and by volcano so that particles from one sample never fall on both sides of a split.
- It contains no Colombian volcano. Any claim about Colombian ash (Nevado del Ruiz, Galeras) is out of reach of this dataset and needs separately collected, expert-labelled Colombian samples.
- Two acquisition setups and lab-made samples make setup and volcano shift testable as held-out groups, which is the closest available proxy for deployment on unseen eruptions.
- The image resolution analysis in the descriptor reports that features shift only below a pixel-per-area threshold that the average image exceeds, so downsampling for edge inference must be reported as a controlled variable.

## Changes

**What:** Corrected the dataset to the 9,087 labelled VolcAshDB particles (4 classes, 22 samples, 10 volcanoes; the 2,721 -EXP particles have no class) with the sample-grouped 5-fold x seeds 0, 1, 2 preparation; pruned the campaign to 9 primary arms on 15 units (10-unit fallback), 162 runs: one ViT-B/16 serves as E1 teacher and E2 Benet reproduction, MobileViT-XS and EfficientFormerV2-S0 dropped, the E4 softmax head shares the E6 kernel m = 64 run, spectral normalization only, Gaussian-process head only and m in {16, 32, 128} become secondary ablations on 5 units (seed 0), the 80/20 split runs only teacher and student; added the campaign cost, the Kaggle and Colab placement and the figshare download with per-file MD5 check.

**Why:** The operator accepted the pruning and the dataset correction on 2026-12-08 (projections/campaign-plan-v02.md): v01 counted 11,808 images from 53 samples and 13 volcanoes, but 2,721 particles carry no main class, and the pruned campaign keeps every hypothesis test at 162 runs instead of 270.

