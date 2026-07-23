<div align="center">

# 🧠 Effect of Noise and Segmentation on STN-Based Brain Image Alignment

**Brain Atlas Slice Alignment — Spatial Transformer Network (STN)**  
**A systematic study of robustness under five noise models, six denoisers, and four segmentation strategies.**

<br>

[![Status](https://img.shields.io/badge/Status-Completed-brightgreen)](#)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![CUDA](https://img.shields.io/badge/CUDA-12.8-76B900?logo=nvidia&logoColor=white)](#)
[![Dataset](https://img.shields.io/badge/Allen_Mouse_Brain-50µm_Coronal-blue)](https://mouse.brain-map.org)
[![NMA](https://img.shields.io/badge/Course-Neuromatch_Academy-purple)](https://neuromatch.io)
[![License](https://img.shields.io/badge/License-MIT-yellow)](#)

<br>

| 🎯 **Core Question** | 🔬 **Dataset** | 🤖 **Model** | 📊 **Experiments** |
| :---: | :---: | :---: | :---: |
| Does noise hurt STN alignment, and can segmentation fix it? | Allen Mouse Brain Atlas, 263 slices × 160×228 px | 2.5M-param CNN → affine STN | 4 experiments, 5 noise types, 6 denoisers |

</div>

---

## 📖 Table of Contents

- [Background & Motivation](#-background--motivation)
- [Contributions](#-contributions)
- [Architecture](#-architecture)
- [Methodology](#-methodology)
  - [Dataset & Preprocessing](#dataset--preprocessing)
  - [Blocked Train / Val / Test Split](#blocked-train--val--test-split)
  - [Synthetic Affine Perturbation](#synthetic-affine-perturbation)
  - [Loss Function](#loss-function)
  - [Evaluation Metrics](#evaluation-metrics)
- [Experiments](#-experiments)
  - [E1 — Baseline STN (Clean Images)](#e1--baseline-stn-clean-images)
  - [E2 — Gaussian Noise Sigma Sweep](#e2--gaussian-noise-sigma-sweep)
  - [E3 — Extended Noise & Denoising](#e3--extended-noise--denoising)
  - [M1 — GCN Segmentation-First Pipeline](#m1--gcn-segmentation-first-pipeline)
  - [M1(1) — Segmentation Method Ablation](#m11--segmentation-method-ablation)
- [Results Summary](#-results-summary)
- [Discussion](#-discussion)
- [Repository Structure](#-repository-structure)
- [Getting Started](#-getting-started)
- [Team](#-team)
- [References & Acknowledgements](#-references--acknowledgements)

---

## 🎯 Background & Motivation

Image registration — aligning one image to a fixed reference — is foundational to neuroimaging. It enables cross-subject comparison, multi-modal fusion, and motion correction. In clinical pipelines, images are rarely acquired under ideal conditions: scanners introduce noise, staining batches vary, and acquisition artifacts are common.

**The Spatial Transformer Network (STN)** (Jaderberg et al., 2015) offers an attractive solution: it learns to predict an affine warp that aligns a moving image to a fixed reference in a single differentiable forward pass, making it suitable for near-real-time use. Tools such as VoxelMorph build on this paradigm. However, two critical preprocessing questions remain underexplored:

1. **How does image noise degrade STN alignment, and which classical denoisers best recover it?**
2. **Does segmenting the brain before alignment improve robustness to noise?**

This project answers both questions systematically on the **Allen Mouse Brain Atlas** (50 µm coronal slices), providing a reproducible benchmark across five noise models, six denoisers, and four segmentation strategies.

---

## ✨ Contributions

- ✅ Complete STN registration framework with blocked train/val/test split to prevent adjacent-slice leakage
- ✅ Synthetic affine perturbation pipeline (rotation ±15°, translation ±10%, scale ±10%)
- ✅ Evaluation across five realistic noise models (Gaussian, Speckle, Salt & Pepper, Poisson, Rician)
- ✅ Systematic denoising benchmark across six classical filters at matched noise conditions
- ✅ Graph Convolutional Network (GCN) segmenter over SLIC superpixels — no `torch_geometric` dependency
- ✅ Four-way segmentation ablation (Ground-Truth Oracle, Otsu, plain CNN, small U-Net)
- ✅ All four metrics tracked: NCC, SSIM, Dice (anatomical), TRE (landmark drift in pixels)
- ✅ Seeded noise for exact reproducibility of every denoiser comparison

---

## 🏗 Architecture

The STN consists of three components chained end-to-end:

```
concat[fixed, moving]  ─────────────────────►  (B, 2, H, W)
                                                     │
                                          ┌──────────▼───────────┐
                                          │    LocalisationNet   │
                                          │                      │
                                          │  Conv7(2→32)+BN+ReLU │
                                          │  MaxPool → H/2, W/2  │
                                          │                      │
                                          │  Conv5(32→64)+BN+ReLU│
                                          │  MaxPool → H/4, W/4  │
                                          │                      │
                                          │  Conv3(64→128)+BN+ReLU│
                                          │  MaxPool → H/8, W/8  │
                                          │                      │
                                          │  Conv3(128→256)+BN+ReLU│
                                          │  AdaptiveAvgPool→4×4 │
                                          │                      │
                                          │  FC(4096→512)→ReLU   │
                                          │  Dropout(0.3)        │
                                          │  FC(512→6)           │
                                          └──────────┬───────────┘
                                                     │  θ  (B, 2, 3)
                                          ┌──────────▼───────────┐
                                          │    Grid Generator    │
                                          │  F.affine_grid(θ, s) │
                                          └──────────┬───────────┘
                                                     │  sampling grid
                                          ┌──────────▼───────────┐
                                          │  Bilinear Sampler    │
                                          │  F.grid_sample(m, g) │
                                          └──────────┬───────────┘
                                                     │
                                                warped image
```

**Total parameters: 2,524,678 (all trainable)**  
The final FC layer is zero-weight-initialised with an identity-transform bias, so training starts from a no-op warp — this gives stable gradients from epoch 1.

---

## 🔬 Methodology

### Dataset & Preprocessing

**Allen Mouse Brain Atlas** — 3D coronal volume at 50 µm resolution, extracted as 2D slices.

| Property | Value |
| :--- | :--- |
| Volume shape | (264, 160, 228) — 264 coronal slices |
| Usable slices | 263 (after edge trimming from blocked split) |
| Image dtype | uint16 → normalised float32 to [0, 1] |
| Annotation | 671 unique region labels → collapsed to 12 coarse anatomical classes + background |
| Slice size | 160 × 228 px (H × W) |

The annotation hierarchy is collapsed to 12 coarse anatomical regions (isocortex, hippocampal formation, olfactory areas, striatum, thalamus, hypothalamus, midbrain, hindbrain, cerebellum, white matter, ventricles, and background), which are used for Dice scoring throughout all experiments.

### Blocked Train / Val / Test Split

Standard random splits would place nearly identical adjacent slices in different sets, creating data leakage. We use a **blocked split** with block size 10 and a 2-slice buffer:

```
┌─────────────────────────────────────────────────────────────┐
│  Slice index:  0   10   20   30   40   50   60   70   ...   │
│                ├────┤    ├────┤    ├────┤    ├────┤         │
│  Blocks:       [B0] [B1] [B2] [B3] [B4] [B5] [B6] ...       │
│  Assignment:  train val test train val  test train ...      │
│                                                             │
│  Each block has 2 slices trimmed from each edge:            │
│  [0,1 | 2,3,4,5,6,7 | 8,9]  →  only {2..7} assigned         │
│         ↑ used ↑              ↑ buffer (not used) ↑         │
└─────────────────────────────────────────────────────────────┘
```

This ensures no two slices from different splits are ever adjacent, while maintaining anterior-posterior coverage across all splits.

| Split | Count | Slice Range | Coverage |
| :--- | :--- | :--- | :--- |
| Train | 111 slices | 2–262 | 99% |
| Val | 24 slices | 52–227 | 67% |
| Test | 24 slices | 22–257 | 90% |

Val and test sets are **deterministic** (fixed seed), so all experiments evaluate on the exact same set of warp challenges.

### Synthetic Affine Perturbation

No pre-misaligned brain pairs exist in the atlas. Training pairs are created synthetically:

```
atlas slice  ─────────────────────────────────►  fixed  (the reference)
atlas slice  + random affine A_pert  ─────────►  moving (the "misaligned" version)
```

The perturbation is composed as:

```
A_pert = T · R · S

  R = [[ s·cos α,  −s·sin α,  0 ],     α   ∈ [−15°, +15°]
       [ s·sin α,   s·cos α,  0 ]]

  S = diag(s, s),                        s   ∈ [0.90, 1.10]

  T = (tₓ, tᵧ),                         tₓ,tᵧ ∈ [−0.10, +0.10]
```

The integer mask is warped with the same transform using nearest-neighbour interpolation to preserve discrete class labels, enabling Dice scoring at evaluation time.

### Loss Function

**Normalised Cross-Correlation (NCC)** is used instead of MSE:

$$\mathcal{L}_{\text{NCC}} = 1 - \frac{\langle I_w - \bar{I}_w,\; I_f - \bar{I}_f \rangle}{\| I_w - \bar{I}_w \| \cdot \| I_f - \bar{I}_f \|}$$

NCC is invariant to additive intensity shifts and global scale — it only measures spatial co-registration, not brightness matching. This matters because brain slices can differ in scanner gain or staining batch.

A regularisation term keeps the predicted affine near the identity:

$$\mathcal{L}_{\text{reg}} = \| A_\theta - I \|^2_F$$

The total loss is:

$$\mathcal{L} = \mathcal{L}_{\text{NCC}} + \lambda \cdot \mathcal{L}_{\text{reg}}, \quad \lambda = 0.01$$

**Optimiser:** Adam (lr = 1e-4), cosine LR annealing over 150 epochs, early stopping (patience = 20). Checkpoint selected on best validation NCC.

### Evaluation Metrics

| Metric | Symbol | Formula | Better |
| :--- | :--- | :--- | :---: |
| Normalised Cross-Correlation | NCC | $\frac{\langle I_w - \bar{I}_w,\; I_f - \bar{I}_f \rangle}{\| I_w - \bar{I}_w \| \| I_f - \bar{I}_f \|}$ | ↑ |
| Structural Similarity Index | SSIM | luminance × contrast × structure | ↑ |
| Mean Anatomical Dice | Dice | $\frac{2\lvert P \cap Q \rvert}{\lvert P \rvert + \lvert Q \rvert}$, averaged over 12 classes | ↑ |
| Target Registration Error | TRE | landmark drift in pixels (8×8 grid of points) | ↓ |

**TRE** measures how far an 8×8 grid of landmarks drifts when the ground-truth warp and the predicted warp are composed. Perfect recovery gives $A_{gt} \cdot A_{pred} \approx I$, so TRE → 0.

---

## 🧪 Experiments

### E1 — Baseline STN (Clean Images)

**Question:** How accurately does a vanilla STN align clean atlas slices under synthetic affine perturbation?

The STN is trained for 150 epochs (early-stopped at epoch 141) on clean images with no noise. The best checkpoint is selected on validation NCC.

#### Results

```
============================================================
FINAL TEST RESULT  (best checkpoint, epoch 95)
============================================================
  Loss = 0.0301   NCC = 0.9700   SSIM = 0.9116
  Dice = 0.9767   TRE  = 1.94 px
============================================================
```

The STN establishes a strong baseline: NCC ≥ 0.97, anatomical Dice ≥ 0.97, and landmark drift below 2 pixels. This confirms the architecture and training pipeline are sound before any noise is introduced.

> [!NOTE]
> The LocalisationNet's identity initialisation was critical: training was stable from epoch 1 and converged monotonically without the oscillations typical of random initialisation.

---

### E2 — Gaussian Noise Sigma Sweep

**Question:** How does Gaussian noise degrade alignment, and at what level does it become catastrophic?

The **already-trained E1 checkpoint is frozen** — no retraining. The moving image is corrupted at five Gaussian noise levels before being passed to the STN.

#### Protocol

```
Trained STN (frozen)
        ↓
  Evaluate at σ ∈ {0.00, 0.05, 0.10, 0.15, 0.20}
        ↓
  Report: NCC / SSIM / Dice / TRE vs σ
```

#### Results

| σ | NCC | SSIM | Dice | TRE (px) |
| :---: | ---: | ---: | ---: | ---: |
| 0.00 (clean) | **0.9700** | **0.9116** | **0.9767** | **1.94** |
| 0.05 | 0.8974 | 0.3832 | 0.9560 | 3.68 |
| 0.10 | 0.7784 | 0.1670 | 0.9295 | 6.22 |
| 0.15 | 0.6569 | 0.0928 | 0.9087 | 8.44 |
| 0.20 | 0.5474 | 0.0600 | 0.8919 | 10.27 |

**Key observations:**

- SSIM collapses immediately at σ=0.05 (from 0.91 to 0.38), well before alignment becomes visually poor. SSIM penalises high-frequency noise that NCC largely ignores.
- NCC degrades more gracefully — it remains above 0.77 through σ=0.10, confirming its noise-robust design.
- Dice is the most resilient metric: even at σ=0.20, anatomical boundary alignment (Dice 0.89) is meaningfully better than random.
- TRE doubles every ~0.05 σ increment, suggesting landmark drift grows roughly linearly with noise variance.

> [!IMPORTANT]
> There is no catastrophic threshold — the STN degrades gracefully across the σ range tested. This motivates E3: can denoising recover the gap?

---

### E3 — Extended Noise Types & Denoising

This section answers E3 in two parts, both using the **frozen E1 checkpoint**.

#### E3-A: Noise Type Sweep

**Five noise models** are applied to the moving image at a fixed strength (equivalent to σ=0.10 Gaussian), and alignment is measured without denoising.

| Noise Type | NCC | SSIM | Dice | TRE (px) |
| :--- | ---: | ---: | ---: | ---: |
| Clean (baseline) | **0.9700** | **0.9116** | **0.9767** | **1.94** |
| Gaussian | 0.7762 | 0.1654 | 0.9290 | 6.28 |
| Speckle | 0.9679 | 0.8748 | **0.9774** | **1.90** |
| Salt & Pepper | 0.5937 | 0.1499 | 0.9528 | 5.05 |
| Poisson | 0.9674 | 0.8652 | 0.9776 | 1.89 |
| **Rician** | **0.5367** | **0.0734** | **0.8265** | **16.15** |

**Key observations:**

- **Speckle and Poisson** are surprisingly benign — the STN treats multiplicative and count-based noise almost as well as clean images (NCC > 0.96, Dice > 0.97). These noise types preserve structural gradients better than additive Gaussian noise.
- **Rician** is the most damaging, reducing Dice by 15 points and pushing TRE to 16 px — over 8× worse than clean. Rician noise corrupts both amplitude and phase structure in a way that severely disrupts the localisation network.
- **Salt & Pepper** degrades NCC the second most (0.59) but preserves Dice better (0.95), suggesting it disrupts global intensity matching more than local boundary alignment.

#### E3-B: Denoising Recovery Sweep

Six classical denoisers are evaluated against **Gaussian noise at σ=0.15** — a level severe enough to show meaningful differences between methods.

> [!NOTE]
> All denoisers process the **same noise draw** (seeded per slice), so comparisons are exact — not across different random seeds.

| Denoiser | NCC | SSIM | Dice | TRE (px) | ΔDice | ΔTRE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| None (noisy baseline) | 0.6537 | 0.0922 | 0.9081 | 8.49 | — | — |
| Gaussian Blur | 0.7188 | 0.1650 | 0.8741 | 11.85 | −0.034 | +3.36 |
| **Median** | **0.8337** | **0.2890** | **0.9415** | **5.16** | **+0.033** | **−3.33** |
| Non-Local Means (NLM) | 0.7754 | 0.2339 | 0.8724 | 12.23 | −0.036 | +3.73 |
| Bilateral | 0.7472 | 0.1589 | 0.9036 | 8.78 | −0.005 | +0.28 |
| Total Variation (TV) | 0.7402 | 0.1973 | 0.8746 | 11.84 | −0.034 | +3.35 |

**Key observations:**

- The **Median filter** is the only denoiser that actually improves alignment over the noisy baseline — it raises NCC by 0.18, recovers 3.3 Dice points, and cuts TRE in half.
- Gaussian blur, NLM, and TV all **hurt alignment** despite reducing visible noise. They over-smooth boundary gradients that the localisation network depends on for fine-grained warp prediction.
- Bilateral filtering is approximately neutral (ΔDice = −0.005), preserving edges slightly better than the smoothing methods — but not enough to beat median.

> [!TIP]
> For a fast, zero-parameter improvement at moderate noise, a 3×3 or 5×5 median filter is the practical recommendation for this STN pipeline.

---

### M1 — GCN Segmentation-First Pipeline

**Question:** Does replacing the raw intensity moving image with a predicted binary brain mask improve STN alignment? Does it improve robustness to noise?

#### Pipeline Design

```
INTENSITY  (E1 baseline):
  moving image ──────────────────────────────► STN ──► aligned

SEG-FIRST (M1):
  moving image ──► SLIC superpixels ──► GCN ──► binary mask ──► STN ──► aligned
```

The hypothesis is that binary masks discard noise along with intensity texture, potentially giving the STN a cleaner signal to work with at high noise levels.

#### GCN Architecture

The segmenter is a **Graph Convolutional Network over SLIC superpixels** — no `torch_geometric` dependency. Each coronal slice is converted to a graph where nodes are SLIC superpixels (N_SEG = 220) and edges connect spatially adjacent regions. The GCN performs node-level binary classification (brain vs. background).

```
Input image (160×228)
        │
   SLIC superpixels  →  220 nodes
        │
   Build adjacency matrix A (normalised: D^{-1/2} A D^{-1/2})
        │
   Node features: mean intensity, std, coordinates (4-dim)
        │
   GCN Layer 1: AXW₁  →  ReLU  →  64 hidden
   GCN Layer 2: AXW₂  →  2 classes (brain / background)
        │
   Per-node softmax  →  scatter to pixel mask
        │
   Binary mask  (160×228)
```

This approach keeps the full pipeline self-contained and runs efficiently without sparse graph libraries.

**GCN segmentation Dice on held-out test slices: 0.9402 ± 0.0151**

A separate STN (same 2.5M-param architecture) is then trained from scratch with GCN masks as inputs, using the same loss function and training protocol as E1.

```
============================================================
FINAL TEST RESULT  — seg-first STN (GCN masks, σ=0)
============================================================
  Loss = 0.0624   NCC = 0.9376   SSIM = 0.9164
  Dice = 0.9633   TRE  = 4.23 px
============================================================
```

#### M1 Results: Intensity vs GCN Seg-First (Noise Sweep)

| σ | Dice (Intensity) | Dice (GCN seg) | ΔDice | TRE (Intensity) | TRE (GCN seg) | ΔTRE |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | **0.9767** | 0.9507 | −0.026 | **1.94** | 6.71 | +4.77 |
| 0.05 | 0.9554 | 0.9395 | −0.016 | 3.75 | 7.04 | +3.28 |
| 0.10 | 0.9290 | 0.8489 | −0.080 | 6.28 | 13.40 | +7.11 |
| 0.15 | 0.9081 | 0.8409 | −0.067 | 8.49 | 14.55 | +6.06 |
| 0.20 | 0.8915 | 0.8427 | −0.049 | 10.31 | 16.70 | +6.39 |

**Finding:** The GCN seg-first pipeline is **worse than intensity at every noise level**. At σ=0, binarisation discards the internal tissue texture that the STN uses for fine-grained alignment, costing 2.6 Dice points and tripling TRE. At σ=0.10+, the GCN produces increasingly noisy masks (it sees noisy input too), amplifying the damage.

> [!IMPORTANT]
> This result does not mean segmentation-first is fundamentally flawed — it could mean the GCN itself is a weak segmenter under noise. M1(1) tests this hypothesis directly.

---

### M1(1) — Segmentation Method Ablation

**Question:** Is the failure specific to the GCN, or is the problem inherent to segmentation-first alignment?

M1 conflated two questions: (1) does binarising to a mask discard critical information? and (2) is the GCN just a bad segmenter? M1(1) separates them by testing four segmenters under the same protocol.

| Segmenter | Type | Clean Dice | Training |
| :--- | :--- | :--- | :--- |
| Ground-Truth (GT Oracle) | Perfect binary mask | 1.000 | None (theoretical ceiling) |
| Otsu Thresholding | Classical, no learning | ~0.93–0.97 | None |
| Plain CNN | Dense classification | **0.9877 ± 0.0089** | 40 epochs |
| Small U-Net | Dense, skip connections | 0.9861 ± 0.0100 | 40 epochs |
| GCN (from M1) | Graph-based | 0.9402 ± 0.0151 | 40 epochs |

Each segmenter uses the exact same train/test split as the GCN in M1, so results are directly comparable.

#### Full Ablation Results

<details>
<summary><strong>Ground-Truth Oracle</strong></summary>

| σ | Dice (Intensity) | Dice (GT seg) | ΔDice | TRE (Intensity) | TRE (GT seg) | ΔTRE |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.9767 | 0.8901 | −0.087 | 1.94 | 11.45 | +9.51 |
| 0.05 | 0.9554 | 0.8901 | −0.065 | 3.75 | 11.45 | +7.70 |
| 0.10 | 0.9290 | 0.8901 | −0.039 | 6.28 | 11.45 | +5.17 |
| 0.15 | 0.9081 | 0.8901 | −0.018 | 8.49 | 11.45 | +2.95 |
| 0.20 | 0.8915 | 0.8901 | −0.002 | 10.31 | 11.45 | +1.14 |

Even perfect segmentation underperforms intensity at clean (−8.7 Dice points). This confirms the binary mask paradigm has an intrinsic ceiling: removing internal texture is always costly when images are clean.
</details>

<details>
<summary><strong>Otsu Thresholding ✅ Best performer</strong></summary>

| σ | Dice (Intensity) | Dice (Otsu) | ΔDice | TRE (Intensity) | TRE (Otsu) | ΔTRE |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.9767 | 0.9607 | −0.016 | 1.94 | 5.48 | +3.53 |
| 0.05 | 0.9554 | **0.9609** | **+0.006** | 3.75 | 5.35 | +1.60 |
| 0.10 | 0.9290 | **0.9504** | **+0.021** | 6.28 | 6.38 | +0.10 |
| 0.15 | 0.9081 | **0.9296** | **+0.021** | 8.49 | **8.27** | **−0.22** |
| 0.20 | 0.8915 | **0.9111** | **+0.020** | 10.31 | **9.83** | **−0.48** |

Otsu **beats the intensity baseline at σ ≥ 0.05**. Its global histogram-based threshold is inherently noise-invariant, so the masks it produces degrade far more slowly than deep segmenter outputs.
</details>

<details>
<summary><strong>Plain CNN Segmenter</strong></summary>

| σ | Dice (Intensity) | Dice (CNN) | ΔDice | TRE (Intensity) | TRE (CNN) | ΔTRE |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.9767 | 0.9635 | −0.013 | 1.94 | 5.91 | +3.97 |
| 0.05 | 0.9554 | 0.8758 | −0.080 | 3.75 | 12.63 | +8.87 |
| 0.10 | 0.9290 | 0.7877 | −0.141 | 6.28 | 20.98 | +14.70 |
| 0.15 | 0.9081 | 0.7779 | −0.130 | 8.49 | 21.95 | +13.46 |
| 0.20 | 0.8915 | 0.7767 | −0.115 | 10.31 | 22.09 | +11.77 |

CNN performs well on clean images (Dice 0.9635) but collapses under noise. TRE exceeds 20 px at σ ≥ 0.10 — worse than any other method.
</details>

<details>
<summary><strong>Small U-Net Segmenter</strong></summary>

| σ | Dice (Intensity) | Dice (U-Net) | ΔDice | TRE (Intensity) | TRE (U-Net) | ΔTRE |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.00 | 0.9767 | 0.9590 | −0.018 | 1.94 | 6.82 | +4.88 |
| 0.05 | 0.9554 | 0.7486 | −0.207 | 3.75 | 25.62 | +21.87 |
| 0.10 | 0.9290 | 0.7501 | −0.179 | 6.28 | 25.22 | +18.94 |
| 0.15 | 0.9081 | 0.7503 | −0.158 | 8.49 | 25.19 | +16.69 |
| 0.20 | 0.8915 | 0.7505 | −0.141 | 10.31 | 25.17 | +14.86 |

U-Net shows the most catastrophic noise collapse: TRE locks at ~25 px from σ=0.05 onward. Greater model complexity did not confer greater noise robustness.
</details>

---

## 📊 Results Summary

| Experiment | Key Finding |
| :--- | :--- |
| **E1 — Clean STN** | NCC 0.97, Dice 0.977, TRE 1.94 px. Strong baseline. |
| **E2 — Gaussian sweep** | Alignment degrades monotonically. NCC falls from 0.97 → 0.55 over σ ∈ [0, 0.20]. |
| **E3-A — Noise types** | Rician and Salt & Pepper are most damaging. Speckle and Poisson are nearly harmless. |
| **E3-B — Denoisers** | Median filter is the only denoiser that improves alignment (+3.3 Dice, −3.3 TRE). Gaussian, NLM, and TV all hurt by over-smoothing gradients. |
| **M1 — GCN seg-first** | Worse than intensity at every σ. Binary masks remove the texture the STN needs for fine-grained alignment. |
| **M1(1) — Ablation** | Otsu beats intensity-STN at σ ≥ 0.05. Deep segmenters (CNN, U-Net) collapse under noise. The problem is unrobust learned segmentation, not an inherent flaw in seg-first registration. |

---

## 💬 Discussion

**Why does the Median filter outperform all other denoisers?** The STN's localisation network is a CNN that detects anatomical boundaries through gradient-like features. Gaussian blur, NLM, and Total Variation all suppress high-frequency content globally, eroding the boundary gradients the STN relies on. The Median filter, by contrast, removes impulse-like noise while preserving step edges — exactly the structural features the CNN uses to predict the warp.

**Why does Rician noise cause the most alignment damage?** Rician noise corrupts both the amplitude and the phase of the MRI-like signal in a correlated, spatially-varying way. Unlike additive Gaussian noise, Rician distortions can make background tissue appear as foreground, and can shift apparent boundaries — two effects that directly mislead the localisation network.

**Why does Otsu beat learned segmenters under noise?** All three learned segmenters (GCN, CNN, U-Net) were trained only on clean images. Under noise, their inputs are out-of-distribution. The more expressive the model, the more tightly it fits the clean-image manifold, and the more catastrophically it fails when inputs shift. Otsu uses a global intensity histogram — a statistic that is inherently noise-averaged and does not overfit to fine spatial patterns.

**Does the seg-first paradigm have any merit?** Yes — the Otsu results demonstrate it can work. At σ ≥ 0.10, Otsu's seg-first pipeline outperforms intensity-only alignment by 2 Dice points and reduces TRE. The failure seen in M1 is specific to learned segmenters without noise augmentation, not a fundamental problem with the pipeline design. Training the segmenter with noise augmentation, or using a more noise-robust feature extractor, would likely close or reverse the gap.

**Why does even perfect (GT) segmentation underperform intensity at σ=0?** A binary brain mask reduces every voxel to one of two values. The STN then has no internal brain structure to anchor the warp prediction — only the outer boundary. Internal anatomical gradients (cortical layers, subcortical nuclei, white matter tracts) carry substantial registration information that is silently discarded by binarisation. This explains why GT Oracle Dice (0.89) sits below intensity Dice (0.97) even at zero noise, and why the gap narrows as noise corrupts the internal structure anyway.

---

## 🗂 Repository Structure

```
Project/
│
├── README.md
├── Dataset/
│   ├── Brain_Data_README.md
│   ├── human_500um.npz
│   └── mouse_50um.npz
│
└── Notebook/
    └── brain-image-alignment.ipynb   ← single analysis notebook
```

The notebook is organized into Part A and Part B, followed by the experiment sections:

| Section | Class / Component | Responsibility |
| :--- | :--- | :--- |
| Part A | `BrainAtlasDataManager` | Load data, visualise slices, create DataLoaders |
| Part B | `STNTrainer` | Model, training loop, evaluation, plots |
| E1–E3 | `NoiseExperiment` | Frozen STN evaluation across noise conditions |
| M1 | GCN segmenter + `MaskPairWrapper` | Seg-first pipeline |
| M1(1) | GT / Otsu / CNN / U-Net + ablation loop | Segmentation method comparison |

---

## 🚀 Getting Started

### Installation

```bash
pip install torch torchvision numpy matplotlib scipy scikit-image tqdm
```

No `torch_geometric` or other graph libraries required — the GCN uses dense normalised adjacency matmuls.

### Data

Place the dataset files in the `Dataset/` folder, using the provided `mouse_50um.npz` and `human_500um.npz` assets. The notebook expects `reference` and `annotation` arrays from the `.npz` file.

The first notebook cells load the dataset, inspect the keys, and prepare the data for the training and evaluation workflow.

### Running

Execute the notebook cells sequentially. All downstream experiments depend on the `STNTrainer` checkpoint produced in Part B (E1).

```python
# Part A — load data
dm = BrainAtlasDataManager('Dataset/mouse_50um.npz')
train_loader, val_loader, test_loader = dm.get_dataloaders(batch_size=8, num_workers=0)

# Part B — train the baseline STN
trainer = STNTrainer(n_classes=dm.n_classes, device='cuda')
trainer.fit(train_loader, val_loader, test_loader, epochs=150, patience=20)
trainer.plot_all(dm.test_ds)

# E2 / E3 / M1 / M1(1) — run in sequence after the above
```

**Hardware used:** NVIDIA Tesla T4, PyTorch 2.11+CUDA 12.8.

---

## 👥 Team

<div align="center">

<table align="center" cellspacing="20">
  <tr>
    <td align="center"><strong>Nazila Ahmadi Daryakenari</strong></td>
    <td align="center"><strong>Emtiaz Ahmed Shawon</strong></td>
    <td align="center"><strong>Syl Wang</strong></td>
  </tr>
  <tr>
    <td align="center"><strong>Olatokun Akano</strong></td>
    <td align="center"><strong>Ajmal Rishdin</strong></td>
    <td align="center"><strong>Jeremiah Daniel</strong></td>
  </tr>
</table>

</div>

---

## 📚 References & Acknowledgements

**Primary reference:**

> Jaderberg, M., Simonyan, K., Zisserman, A., & Kavukcuoglu, K. (2015). Spatial Transformer Networks. *Advances in Neural Information Processing Systems (NeurIPS)*, 28.

**Dataset:**

> Allen Institute for Brain Science (2011). Allen Mouse Brain Atlas [dataset]. Available from: https://mouse.brain-map.org

**Related work and papers reviewed:**

- Balakrishnan, G., et al. (2019). VoxelMorph: A Learning Framework for Deformable Medical Image Registration. *IEEE TMI*.
- Kipf, T. N., & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. *ICLR*.
- Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*.
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep Residual Learning for Image Recognition. *CVPR*.
- Krull, A., Buchholz, T.-O., & Jug, F. (2019). Noise2Void: Learning Denoising from Single Noisy Images. *CVPR*.
- Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). Graph Attention Networks. *ICLR*.

**Completed as part of the [Neuromatch Academy (NMA)](https://neuromatch.io) curriculum.**  
Dataset provided by the **Allen Institute for Brain Science**.

---

<div align="center">

</div>
