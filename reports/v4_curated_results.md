# AD-TRACE v4.0 Curated (Clean Causal Training) Report

- **Training Cohort (Noisy Tier-3 Excluded):** `n = 281` (`73` Pos, `208` Ctrl)
- **Causal Validation (`n = 61`, LOSO-STRING, Threshold `0.50`):** **96.72% Accuracy** | **0.9878 ROC-AUC** | **0.9073 MCC** | `TP=13, TN=46, FP=1, FN=1`
- **No-STRING Ablation (`n = 61`, Zero Interactome, Threshold `0.50`):** **90.16% Accuracy** | **0.9536 ROC-AUC** | **0.7219 MCC**
- **Full Validation (`n = 213`, Threshold `0.50`):** **63.85% Accuracy** | **0.7178 ROC-AUC**