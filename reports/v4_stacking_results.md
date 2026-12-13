# AD-TRACE v4.0 Modality-Balanced Late-Fusion Report

## 1. Modality Ablation on Full Validation Cohort (n=213, Zero-Leakage MMseqs2 Split)

| Configuration | Balanced Dims | Accuracy | 95% Wilson CI | Balanced Acc | Sensitivity | Specificity | ROC-AUC | PR-AUC | MCC | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. ProtT5-XL Only (PCA-280) | 280 | **63.38%** | 56.73%-69.56% | 63.36% | 59.43% | 67.29% | 0.7026 | 0.6879 | 0.2681 | 0.2198 |
| 2. ProtT5 + AD Motifs & Ext Biophysics | 332 | **66.67%** | 60.09%-72.65% | 66.69% | 72.64% | 60.75% | 0.6893 | 0.6860 | 0.3362 | 0.2197 |
| 3. ProtT5 + Seq + AlphaFold 3D | 339 | **66.20%** | 59.61%-72.21% | 66.18% | 62.26% | 70.09% | 0.7135 | 0.6870 | 0.3246 | 0.2153 |
| 4. ProtT5 + Seq + 3D + GTEx Brain | 346 | **64.32%** | 57.68%-70.45% | 64.38% | 76.42% | 52.34% | 0.6879 | 0.6529 | 0.2961 | 0.2217 |
| 5. ProtT5 + Seq + 3D + GTEx + Subcell/Pathways/Domains | 380 | **63.38%** | 56.73%-69.56% | 63.40% | 67.92% | 58.88% | 0.6935 | 0.6621 | 0.2691 | 0.2254 |
| 6. Full 400-d Multi-Omics (+ 4-Pathway STRING) | 400 | **64.32%** | 57.68%-70.45% | 64.35% | 71.70% | 57.01% | 0.7148 | 0.6786 | 0.2902 | 0.2151 |

## 2. Per-Modality Expert Standalone AUCs & Meta-Learner Weights (n=213)

| Expert | Standalone ROC-AUC | Meta-Learner Weight |
|---|---:|---:|
| `prott5` | 0.7064 | +1.2249 |
| `seq_motif` | 0.5927 | +0.1805 |
| `ext_biophysics` | 0.5191 | -0.3552 |
| `alphafold_3d` | 0.5950 | +0.2588 |
| `gtex_brain` | 0.5868 | +0.9098 |
| `subcellular` | 0.6629 | +1.6005 |
| `pathways` | 0.5694 | +0.4612 |
| `domains` | 0.5851 | +1.6827 |
| `string_v4` | 0.6203 | +1.4135 |
| `joint_xgb` | 0.6824 | +1.2632 |
| `joint_mlp` | 0.7711 | +0.5366 |

## 3. Causal Cohort Benchmark (n=61, Threshold=0.50 Calibrated)
- **Accuracy:** 83.61% (95% CI: 72.39%-90.84%)
- **ROC-AUC:** 0.9612 | **PR-AUC:** 0.8945 | **MCC:** 0.6455
- **Sensitivity:** 92.86% | **Specificity:** 80.85% | **Brier:** 0.1016