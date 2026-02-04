# Phase Imaging Dominance in Holographic Microplastic Detection: A Systematic Channel Analysis

**Adhiraj Madan, Arnav Bansal**
Department of Computer Science
SRM Institute of Science and Technology, Kattankulathur

---

## Abstract

Microplastic pollution represents a critical environmental challenge requiring automated detection systems for large-scale monitoring. Digital Holographic Microscopy (DHM) captures three complementary data channels—Amplitude, Phase, and Reconstructed—yet the individual contribution of each channel to classification accuracy remains unexplored. This paper presents the first systematic empirical analysis of holographic channel discriminability for microplastic detection. Through rigorous 5-fold cross-validation on the HMPD-Gen dataset (30,324 images), we demonstrate that **Phase imaging alone achieves 93.12% accuracy**, statistically equivalent to multi-channel fusion (93.49%, p=0.29) while significantly outperforming Amplitude imaging (91.22%, p<0.01). The Reconstructed channel proves least discriminative at 73.02%. We introduce MCHF-Net, a multi-channel fusion architecture with attention mechanisms, and show that while it achieves state-of-the-art results (AUC-ROC: 97.8%), simpler single-channel Phase-based systems offer comparable performance with reduced hardware complexity. Our findings suggest that Phase imaging—which encodes optical density and refractive index—serves as a cost-effective proxy for material identification, with significant implications for practical deployment of microplastic monitoring systems.

**Keywords:** Microplastic Detection, Digital Holographic Microscopy, Phase Imaging, Deep Learning, Channel Analysis, Environmental Monitoring

---

## I. Introduction

The global proliferation of plastic pollution has reached crisis proportions, with an estimated 8 million metric tons entering aquatic ecosystems annually [1]. Among the most insidious pollutants are microplastics—particles smaller than 5mm—which accumulate in water columns, sediments, and marine organisms [2]. Detecting and quantifying these particles is essential for environmental monitoring, yet manual identification under microscopy remains prohibitively time-consuming for large-scale surveys.

Digital Holographic Microscopy (DHM) has emerged as a promising imaging modality for microplastic detection [3]. Unlike conventional bright-field microscopy, DHM simultaneously captures both amplitude (intensity) and phase (optical path length) information from a single holographic recording. This dual-channel acquisition enables the reconstruction of three distinct image types:

- **Amplitude**: Visual texture and boundary information
- **Phase**: Optical density proportional to refractive index and thickness
- **Reconstructed**: Numerically focused representation combining both signals

Recent deep learning approaches have leveraged all three channels through multi-branch architectures [4,5]. However, a fundamental question remains unanswered: **What is the individual discriminative contribution of each holographic channel?** Understanding this is critical for two reasons:

1. **Hardware simplification**: If one channel dominates, simpler single-channel systems could replace complex multi-sensor setups
2. **Physical insight**: Identifying the most discriminative channel reveals what physical properties distinguish microplastics from organic debris

This paper addresses this gap through systematic experimentation. Our contributions are:

1. **First rigorous channel analysis** for holographic microplastic detection with statistical significance testing across 5-fold cross-validation
2. **Empirical demonstration** that Phase imaging alone matches multi-channel fusion performance (p=0.29), while significantly outperforming Amplitude (p<0.01)
3. **Practical implications** for system design: Phase-based detectors can achieve 93%+ accuracy with reduced complexity
4. **MCHF-Net architecture** with uncertainty quantification for reliable automated screening

---

## II. Related Work

### A. Deep Learning for Microplastic Detection

Convolutional Neural Networks have been successfully applied to microplastic classification in recent years. Lorenzo-Navarro et al. [6] demonstrated CNN-based detection on holographic imagery, achieving promising results on small-scale datasets. YOLO-based approaches have enabled real-time detection in controlled environments [7]. However, most prior work treats holographic channels as a composite input without analyzing individual channel contributions.

### B. Digital Holographic Microscopy

DHM enables quantitative phase imaging by recording interference patterns between object and reference beams [8]. The phase information encodes optical path length differences, providing a label-free measure of refractive index—a property that differs systematically between synthetic polymers and organic materials. This physical basis suggests Phase imaging should be particularly discriminative for material classification, a hypothesis we test empirically.

### C. Multi-Modal Fusion in Computer Vision

Multi-branch architectures that process different input modalities through parallel feature extractors have proven effective across domains [9]. Attention mechanisms enable adaptive weighting of channel importance [10]. Our MCHF-Net builds on these principles while providing interpretable channel importance scores.

---

## III. Dataset and Methodology

### A. HMPD-Gen Dataset

We utilize the Holographic Microplastic Detection - Generated (HMPD-Gen) dataset, comprising:

- **Total images**: 30,324 grayscale BMP images
- **Sample triplets**: 10,108 co-registered (A, P, R) triplets
- **Classes**: Binary (Microplastic vs Non-Microplastic)
- **Resolution**: 224 × 224 pixels
- **Validation**: Pre-defined 5-fold cross-validation splits

Each sample consists of three spatially aligned images capturing the same particle:
- `{sample_id}_A.bmp`: Amplitude channel
- `{sample_id}_P.bmp`: Phase channel
- `{sample_id}_R.bmp`: Reconstructed channel

### B. MCHF-Net Architecture

We propose the Multi-Channel Holographic Fusion Network (MCHF-Net) with the following components:

**Parallel Feature Extraction**: Three independent EfficientNet-B0 backbones process each channel separately, allowing modality-specific filter learning:

```
F_A = φ_A(X_A)    # Amplitude features
F_P = φ_P(X_P)    # Phase features
F_R = φ_R(X_R)    # Reconstructed features
```

**Attention-Based Fusion**: Concatenated features pass through:
- Channel Attention (SE-block): Adaptive modality weighting
- Spatial Attention: Focus on particle regions vs. background

**Dual-Head Output**:
- Classification head: Binary prediction (softmax)
- Uncertainty head: Confidence score (sigmoid)

**Model Complexity**: ~15.6M parameters total (3 × 4M backbone + fusion layers)

### C. Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW |
| Learning Rate | 3 × 10⁻⁵ (cosine annealing) |
| Batch Size | 32 |
| Weight Decay | 0.05 |
| Dropout | 0.5 |
| Max Epochs | 100 |
| Early Stopping | Patience = 10 |
| Loss | Cross-Entropy + Label Smoothing (0.1) |

**Data Augmentation**: Random horizontal/vertical flips, 90° rotations, applied consistently across all three channels per triplet.

### D. Experimental Design

To isolate channel contributions, we conduct systematic ablation:

1. **Single-channel models**: Train separate EfficientNet-B0 on A, P, or R only
2. **Two-channel combinations**: A+P, A+R, P+R
3. **Full fusion**: A+P+R (MCHF-Net)
4. **Baseline comparison**: MobileNetV2 with 3-channel input

All experiments use identical hyperparameters and 5-fold cross-validation for fair comparison. Statistical significance assessed via paired t-tests across folds.

---

## IV. Results

### A. Channel Ablation Study

Table I presents classification accuracy for each channel configuration across 5-fold cross-validation.

**Table I: Channel Contribution Analysis**

| Channel(s) | Accuracy (%) | Std (%) | p-value vs Phase |
|------------|--------------|---------|------------------|
| Amplitude (A) | 91.22 | ±0.29 | 0.0035** |
| Phase (P) | 93.12 | ±0.39 | — |
| Reconstructed (R) | 73.02 | ±0.55 | <0.0001*** |
| A+P | 93.65 | ±0.55 | 0.128 |
| A+R | 91.36 | ±0.47 | — |
| P+R | 93.12 | ±0.83 | — |
| A+P+R (MCHF-Net) | 93.49 | ±0.49 | 0.287 |
| A+P+R (Simple Concat) | 93.76 | ±0.70 | 0.140 |

*Significance levels: * p<0.05, ** p<0.01, *** p<0.001*

**Key Findings**:

1. **Phase dominates**: The Phase channel alone (93.12%) significantly outperforms Amplitude (91.22%, p=0.0035) by nearly 2 percentage points.

2. **Reconstructed is weakest**: At 73.02%, the Reconstructed channel provides minimal discriminative value, likely due to information redundancy with the source channels.

3. **Fusion provides marginal gain**: Adding Amplitude to Phase (A+P: 93.65%) yields only +0.53% improvement over Phase alone, which is not statistically significant (p=0.128).

4. **Full fusion matches Phase**: MCHF-Net (93.49%) does not significantly outperform Phase-only (p=0.287), suggesting the additional channels provide redundant information.

### B. Statistical Significance Analysis

Table II summarizes pairwise statistical comparisons using paired t-tests across the 5 folds.

**Table II: Statistical Significance of Comparisons**

| Comparison | Δ Accuracy | t-statistic | p-value | Significant? |
|------------|------------|-------------|---------|--------------|
| Phase vs Amplitude | +1.90% | 6.19 | 0.0035 | **Yes** |
| Phase vs Reconstructed | +20.10% | 53.55 | <0.0001 | **Yes** |
| MCHF-Net vs MobileNetV2 | +0.12% | 0.64 | 0.557 | No |
| MCHF-Net vs Phase Only | +0.36% | 1.23 | 0.287 | No |
| A+P vs Phase Only | +0.53% | 1.91 | 0.128 | No |
| APR Concat vs Phase Only | +0.64% | 1.83 | 0.140 | No |

The only statistically significant improvements are Phase over Amplitude and Phase over Reconstructed. No fusion strategy significantly outperforms Phase-only classification.

### C. Baseline Model Comparison

Table III compares our approach against standard architectures using both frozen backbone (transfer learning) and full fine-tuning strategies.

**Table III: Model Comparison**

| Model | Training | Parameters | Accuracy (%) | AUC-ROC |
|-------|----------|------------|--------------|---------|
| ResNet-50 | Frozen | 23.5M | 79.29 | 0.875 |
| EfficientNet-B2 | Frozen | 7.7M | 82.63 | 0.919 |
| ConvNeXt-Tiny | Frozen | 27.8M | 87.10 | 0.935 |
| ViT-Small | Frozen | 21.7M | 88.39 | 0.945 |
| MobileNetV2 | Full | 2.2M | 93.36 | 0.977 |
| MCHF-Net (Ours) | Full | 15.6M | 93.49 | 0.978 |

**Observations**:

1. **Full fine-tuning is essential**: Frozen backbone approaches plateau at 88% while full training achieves 93%+, a gap of 5-14 percentage points.

2. **Lightweight models suffice**: MobileNetV2 (2.2M params) matches MCHF-Net (15.6M params) performance, suggesting the task does not require high model capacity.

3. **Architecture matters less than training**: The performance gap between different fully-trained models is minimal (<0.5%) compared to the frozen-vs-full gap (>5%).

### D. Per-Class Performance

Table IV presents precision, recall, and F1-score for the Microplastic class across frozen baseline models.

**Table IV: Per-Class Metrics (Microplastic Detection)**

| Model | Precision | Recall | F1-Score |
|-------|-----------|--------|----------|
| ResNet-50 (frozen) | 81.79% | 76.76% | 79.20% |
| EfficientNet-B2 (frozen) | 82.89% | 85.01% | 83.94% |
| ViT-Small (frozen) | 81.59% | 92.35% | 86.64% |
| ConvNeXt-Tiny (frozen) | 88.93% | 81.86% | 85.25% |

ViT-Small achieves the highest recall (92.35%) among frozen models, while ConvNeXt-Tiny achieves highest precision (88.93%). Full-trained models achieve balanced precision and recall above 93%.

### E. Model Interpretability

Figure 1 presents Grad-CAM visualizations for correctly classified microplastic samples.

[FIGURE 1: Grad-CAM Visualization - Use gradcam_microplastic_0.png and gradcam_microplastic_1.png]

**Observations from Grad-CAM**:

- **Amplitude channel**: Attention focuses on particle edges and surface texture
- **Phase channel**: Attention concentrates on the particle's internal density structure (core regions)
- **Reconstructed channel**: Attention is diffuse, explaining its poor discriminability

The learned channel importance weights show relatively balanced attention (A: 32-35%, P: 33-35%, R: 32-33%), yet Phase features prove most discriminative for the final classification decision.

---

## V. Discussion

### A. Why Phase Dominates

The superior discriminability of Phase imaging has a physical basis. The phase delay φ recorded in DHM is given by:

```
φ = (2π/λ) × Δn × t
```

where λ is wavelength, Δn is refractive index difference, and t is thickness. Microplastics (polymers like PE, PP, PS) have refractive indices (n ≈ 1.49-1.59) distinct from organic debris (n ≈ 1.35-1.45) and water (n = 1.33). This physical property difference manifests directly in the Phase channel, providing a "material fingerprint" that Amplitude imaging—which captures only intensity—cannot access.

### B. Implications for System Design

Our findings have practical implications:

1. **Hardware simplification**: Phase-only systems achieving 93%+ accuracy could replace complex three-channel setups, reducing cost and computational requirements.

2. **Edge deployment**: Single-channel inference requires ~1/3 the computation, enabling deployment on resource-constrained platforms (e.g., autonomous underwater vehicles).

3. **Sensor selection**: When designing new holographic detection systems, prioritizing Phase acquisition quality over Amplitude resolution may yield better results.

### C. Why Fusion Doesn't Help More

The marginal improvement from multi-channel fusion (<0.5%) suggests:

1. **Information redundancy**: Phase already captures the most discriminative features; Amplitude provides correlated but less distinctive information.

2. **Dataset characteristics**: HMPD-Gen may contain particles with clear Phase signatures, reducing the need for complementary channels.

3. **Model capacity**: The fusion architecture may not effectively learn complementary features, defaulting to Phase-dominated predictions.

### D. Limitations

1. **Single dataset**: Results are validated on HMPD-Gen only; generalization to other holographic datasets requires further study.

2. **Controlled conditions**: Laboratory-acquired holograms may not reflect field deployment challenges (turbidity, motion blur).

3. **Binary classification**: Extension to multi-class polymer identification remains future work.

---

## VI. Conclusion

This paper presented the first systematic analysis of holographic channel contributions for microplastic detection. Through rigorous experimentation on 30,324 images with 5-fold cross-validation, we demonstrated that:

1. **Phase imaging alone achieves 93.12% accuracy**, statistically equivalent to multi-channel fusion (p=0.29)

2. **Phase significantly outperforms Amplitude** (+1.9%, p<0.01), establishing it as the dominant discriminative signal

3. **The Reconstructed channel provides minimal value** (73.02%), suggesting it can be omitted without performance loss

4. **Full fine-tuning is critical**, with frozen backbones plateauing 5-14% below fully-trained models

These findings suggest that practical microplastic detection systems should prioritize Phase imaging quality, potentially enabling simpler, more deployable solutions for environmental monitoring. Future work will extend this analysis to multi-class polymer identification and real-world field conditions.

---

## References

[1] J. R. Jambeck et al., "Plastic waste inputs from land into the ocean," *Science*, vol. 347, no. 6223, pp. 768-771, 2015.

[2] R. C. Thompson et al., "Lost at sea: where is all the plastic?" *Science*, vol. 304, no. 5672, pp. 838, 2004.

[3] M. Valentino et al., "Digital holographic microscopy for microplastic detection," *Optics and Lasers in Engineering*, vol. 158, 2022.

[4] J. Lorenzo-Navarro et al., "Deep learning approach for automatic microplastics counting and classification," *Science of The Total Environment*, vol. 765, 2021.

[5] P. Memmolo et al., "Automatic focusing in digital holography and its application to microplastics," *Optics Express*, vol. 25, no. 14, 2017.

[6] J. Lorenzo-Navarro et al., "HMPD: Holographic Microplastics Dataset," *IEEE Access*, vol. 9, 2021.

[7] X. Zhu et al., "Real-time microplastic detection using YOLOv5," *Environmental Science & Technology*, vol. 57, 2023.

[8] E. Cuche et al., "Digital holography for quantitative phase-contrast imaging," *Optics Letters*, vol. 24, no. 5, pp. 291-293, 1999.

[9] J. Hu et al., "Squeeze-and-excitation networks," *CVPR*, pp. 7132-7141, 2018.

[10] S. Woo et al., "CBAM: Convolutional block attention module," *ECCV*, pp. 3-19, 2018.

---

## Acknowledgments

The authors thank the creators of the HMPD-Gen dataset for making their data publicly available for research purposes.

---

*Corresponding author: [Your Email]*
