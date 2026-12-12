<!-- proposal-workspace:artifact:v1 -->
# Kernel-attention shallow vision transformers for calibrated edge classification of Colombian volcanic ash

## Degraded accuracy-per-parameter of volcanic ash componentry classifiers deployable offline on smartphones and embedded boards for Colombian volcano monitoring

Kernel-attention shallow vision transformers for calibrated edge classification of Colombian volcanic ash. Degraded accuracy-per-parameter of volcanic ash componentry classifiers deployable offline on smartphones and embedded boards for Colombian volcano monitoring. Three direct causes sustain this problem: quadratic softmax self-attention and deep stacks make accurate vision-transformer ash classifiers too heavy for INT8 edge inference (DC1); labeled ash images for Colombian volcanoes are scarce and domain-shifted, since VolcAshDB covers other volcanoes and imaging setups (DC2); and overconfident softmax heads in compact models give uncalibrated componentry predictions under smartphone-microscope domain shift (DC3). The proposal rests on three pillars. C1 is a shallow kernel-attention vision transformer student, with random-feature attention and Nystrom attention as an ablation, 8-pixel patches, at most four blocks and at most five million parameters, distilled from a ViT teacher retrained on the same split. C2 is a deep or shallow kernel head, a random Fourier feature Gaussian-process head in the style of SNGP, placed on the distilled features for calibration and out-of-distribution detection. C3 is teacher distillation, INT8 edge deployment on a Raspberry Pi 5 and a smartphone, few-shot fine-tuning on Colombian ash samples and per-particle morphometry; morphometry is reported descriptively and no hypothesis of this revision tests it. H1 predicts a macro F1 of at least 0.90 on VolcAshDB 2025 under a sample-wise split, within 0.03 of our own retrained ViT teacher, at five million parameters or fewer, with lower latency than softmax attention at equal depth with 8-pixel patches. H2 predicts that the kernel head lowers expected calibration error against the softmax head at equal parameters, with a macro F1 drop of at most 0.01 and a higher out-of-distribution AUROC. H3 predicts that INT8 quantization of the linear layers, with the random-feature map kept in FP16, costs at most one macro F1 point and that fine-tuning on a small Colombian set recovers the domain-shift loss. The thresholds are design targets set by the authors, not published results; the 0.93 macro F1 of Benet et al. 2024 is an external reference obtained on VolcAshDB 2024 with a particle-wise random split and is not directly comparable.

## 1. Formulation

An image is split into $N$ patch tokens $X \in \mathbb{R}^{N \times d}$, and each attention head projects $Q = X W_Q$, $K = X W_K$ and $V = X W_V$ with head width $d_h$. With 224-pixel inputs and the class token, 16-pixel patches give $N = 197$ and 8-pixel patches give $N = 785$.

### 1.1 Kernel attention (C1)

Softmax attention is the baseline and costs $O(N^2 d_h)$ per head.

$$
A = \operatorname{softmax}\left( \frac{Q K^\top}{\sqrt{d_h}} \right) V
\tag{1}
$$

Read row by row, it is a kernel smoother with the exponential kernel $\kappa$.

$$
\operatorname{Att}(X)_i = \frac{\sum_{j=1}^{N} \kappa(q_i, k_j)\, v_j}{\sum_{j=1}^{N} \kappa(q_i, k_j)}, \qquad \kappa(q, k) = \exp\left( \frac{q^\top k}{\sqrt{d_h}} \right)
\tag{2}
$$

Positive random features, as in Performer, estimate that kernel without bias once queries and keys are rescaled as $u = q / d_h^{1/4}$.

$$
\phi(u) = \frac{1}{\sqrt{m}} \left[ \exp\left( \omega_r^\top u - \frac{\lVert u \rVert^2}{2} \right) \right]_{r=1}^{m}, \qquad \omega_r \sim \mathcal{N}(0, I_{d_h}), \qquad \mathbb{E}\left[ \phi(q)^\top \phi(k) \right] = \exp(q^\top k)
\tag{3}
$$

Associativity of the matrix product then gives linear attention, at cost $O(N m d_h)$ per head.

$$
\hat{A} = D^{-1} \phi(Q) \left( \phi(K)^\top V \right), \qquad D = \operatorname{diag}\left( \phi(Q)\, \phi(K)^\top \mathbf{1}_N \right)
\tag{4}
$$

The ablation arm replaces (Ec. 3) and (Ec. 4) with a Gaussian kernel approximated by the Nystrom method over a landmark set $\mathcal{L}$, as in SOFT. The bandwidth $h$ is to be taken from the SOFT text, which is not yet ingested.

$$
S \approx S_{:,\mathcal{L}} \left( S_{\mathcal{L},\mathcal{L}} \right)^{+} S_{\mathcal{L},:}, \qquad S_{ij} = \exp\left( -\frac{\lVert q_i - k_j \rVert^2}{2h} \right)
\tag{5}
$$

Assumption: for an embedding width $d = 192$, attention is about 15% of a block's multiply-accumulates at $N = 197$ and about 40% at $N = 785$, so the latency claim of H1 is stated for 8-pixel patches only.

### 1.2 Kernel head (C2)

Spectral normalization bounds the spectral norm of each hidden weight matrix by $c$, the condition SNGP identifies for distance awareness.

$$
W \leftarrow \frac{W}{\max\left( 1, \lVert W \rVert_2 / c \right)}
\tag{6}
$$

The output layer is a Gaussian process approximated with $D_L$ random Fourier features of the student embedding $z$; $W_L$ and $b_L$ are drawn once and kept fixed.

$$
\Phi(z) = \sqrt{\frac{2}{D_L}} \cos\left( W_L z + b_L \right), \qquad (W_L)_{ij} \sim \mathcal{N}(0, 1/d), \qquad (b_L)_i \sim \mathcal{U}(0, 2\pi), \qquad g_k(z) = \Phi(z)^\top \beta_k
\tag{7}
$$

A Laplace approximation gives the posterior covariance over the $n$ training examples, with $\Phi_i = \Phi(z_i)$. This revision adopts one covariance shared by the $K$ classes, with $\hat{p}_i = \max_k p_{ik}$, as a design choice for cost; the SNGP paper states a per-class form.

$$
\Sigma^{-1} = I + \sum_{i=1}^{n} \hat{p}_i \left( 1 - \hat{p}_i \right) \Phi_i \Phi_i^\top, \qquad \sigma^2(x) = \Phi(x)^\top \Sigma\, \Phi(x)
\tag{8}
$$

The mean-field adjustment shrinks the logits toward uniform as the predictive variance grows.

$$
p(y = k \mid x) \approx \operatorname{softmax}_k\left( \frac{g_k(z)}{\sqrt{1 + \lambda\, \sigma^2(x)}} \right), \qquad \lambda = \frac{\pi}{8}
\tag{9}
$$

### 1.3 Distillation, quantization and metrics (C3)

The student logits $s$ are trained against the label $y$ and the teacher logits $t$ with temperature $\tau$ and weight $\alpha$. The teacher of Benet et al. 2024 is trained on the four classes at once and predicts the class of highest probability, so a softmax teacher fits this loss.

$$
\mathcal{L} = (1 - \alpha)\, \operatorname{CE}\left( y, \operatorname{softmax}(s) \right) + \alpha\, \tau^2\, \operatorname{KL}\left( \operatorname{softmax}(t / \tau) \,\middle\|\, \operatorname{softmax}(s / \tau) \right)
\tag{10}
$$

Affine INT8 quantization maps a real value $r$ with scale $S$ and zero point $Z$. It applies to the linear layers; the map $\phi$ of (Ec. 3) stays in FP16 because its exponentials do not fit the INT8 range.

$$
q = \operatorname{clamp}\left( \operatorname{round}(r / S) + Z,\, -128,\, 127 \right), \qquad r \approx S \left( q - Z \right)
\tag{11}
$$

Macro F1 averages the per-class F1 over the $K = 4$ classes, written with the counts of true positives $\mathrm{TP}_k$, false positives $\mathrm{FP}_k$ and false negatives $\mathrm{FN}_k$ of class $k$; a class term whose denominator is 0 is defined as 0.

$$
F_1^{\mathrm{macro}} = \frac{1}{K} \sum_{k=1}^{K} \frac{2\, \mathrm{TP}_k}{2\, \mathrm{TP}_k + \mathrm{FP}_k + \mathrm{FN}_k}
\tag{12}
$$

Expected calibration error compares accuracy and confidence over $M$ confidence bins $B_b$ of the $n$ test examples.

$$
\operatorname{ECE} = \sum_{b=1}^{M} \frac{\lvert B_b \rvert}{n} \left\lvert \operatorname{acc}(B_b) - \operatorname{conf}(B_b) \right\rvert
\tag{13}
$$

### 1.4 Formal hypotheses

All three are measured on VolcAshDB 2025 under a sample-wise split, with $\theta$ the student parameters and $T$ our own retrained ViT teacher.

$$
\mathrm{H1}: \quad F_1^{\mathrm{macro}}(\theta) \geq 0.90, \qquad F_1^{\mathrm{macro}}(T) - F_1^{\mathrm{macro}}(\theta) \leq 0.03, \qquad \lvert \theta \rvert \leq 5 \times 10^{6}
\tag{14}
$$

$$
\mathrm{H2}: \quad \operatorname{ECE}_{\mathrm{GP}} < \operatorname{ECE}_{\mathrm{softmax}}, \qquad F_1^{\mathrm{softmax}} - F_1^{\mathrm{GP}} \leq 0.01, \qquad \operatorname{AUROC}_{\mathrm{GP}} > \operatorname{AUROC}_{\mathrm{softmax}}
\tag{15}
$$

$$
\mathrm{H3}: \quad F_1^{\mathrm{FP32}} - F_1^{\mathrm{INT8}} \leq 0.01
\tag{16}
$$

The Colombian recovery part of H3 is tested by the experimental protocol and carries no threshold in this revision.

Constellation view of this revision: `research-concept-kernel-attention-shallow-vision-transformers-for-calibrated-r04.graph.html`.

