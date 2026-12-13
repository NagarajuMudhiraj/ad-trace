"""
scripts/generate_completion_figures.py
Generates 6 IEEE single-column (3.5-in wide, 300 DPI) PNG figures in
reports/completion/figures/ using ONLY saved models, cached validation features,
and saved training histories (zero retraining, zero tuning, zero simulated curves):
1. roc_curves.png          (n=213 validation)
2. pr_curves.png           (n=213 validation)
3. calibration_curve.png   (n=213 validation)
4. roc_pr_n61.png          (n=61 causal validation subset)
5. training_curves.png     (saved CNN / CNN+BiLSTM epoch histories)
6. embedding_projection.png (deterministic 2D PCA of validation ProtT5-XL embeddings)
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score, confusion_matrix
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WORKSPACE)

DATA_PROCESSED = os.path.join(WORKSPACE, "data", "processed")
DATA_MODELING = os.path.join(WORKSPACE, "data", "modeling")
EMB_DIR = os.path.join(DATA_MODELING, "embeddings", "prott5")
V4_DIR = os.path.join(DATA_MODELING, "v4_features")
OUT_DIR = os.path.join(WORKSPACE, "reports", "completion", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# IEEE single-column typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 6.5,
    "axes.edgecolor": "#94a3b8",
    "axes.linewidth": 0.8,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
})

STD_AA = sorted(list("ACDEFGHIKLMNPQRSTVWY"))
DIPEPTIDES = [a1 + a2 for a1 in STD_AA for a2 in STD_AA]
STD_AA_STR = "ACDEFGHIKLMNPQRSTVWY"
SEEDS_V3 = ["APP", "PSEN1", "PSEN2", "MAPT", "APOE"]
HUMAN_CODON_GC = {
    'A': 0.70, 'C': 0.65, 'D': 0.45, 'E': 0.50, 'F': 0.35,
    'G': 0.75, 'H': 0.45, 'I': 0.30, 'K': 0.30, 'L': 0.45,
    'M': 0.40, 'N': 0.35, 'P': 0.75, 'Q': 0.55, 'R': 0.65,
    'S': 0.55, 'T': 0.50, 'V': 0.60, 'W': 0.60, 'Y': 0.35,
}


def save_ieee(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {path}")


def extract_v3_dna(seq):
    n = len(seq)
    if n == 0:
        return [0.0] * 27
    aac = [seq.count(a) / n for a in STD_AA_STR]
    gc_exp = float(np.mean([HUMAN_CODON_GC.get(a, 0.5) for a in seq]))
    cpg = float(sum(seq.count(a) for a in "RPA") / n)
    purine = float(sum(seq.count(a) for a in "AGKR") / n)
    net_charge = float((seq.count("K") + seq.count("R") - seq.count("D") - seq.count("E")) / n)
    aliphatic = float((seq.count("I") + seq.count("L") + seq.count("V")) / n)
    aromatic = float((seq.count("F") + seq.count("W") + seq.count("Y")) / n)
    cds_len_log = float(np.log1p(n * 3))
    return aac + [gc_exp, cpg, purine, net_charge, aliphatic, aromatic, cds_len_log]


def main():
    df_val = pd.read_csv(os.path.join(DATA_MODELING, "validation_model.csv"))
    df_v1 = pd.read_csv(os.path.join(DATA_PROCESSED, "Alzheimer_Protein_Sequence_Dataset_v1.0.csv"))
    df_ot = pd.read_csv(os.path.join(WORKSPACE, "OT-MONDO_0004975-associated-targets-10_7_2026-v26_09.tsv"), sep="\t")
    val_emb = np.load(os.path.join(EMB_DIR, "validation_embeddings.npy")).astype(np.float32)
    val_npz = np.load(os.path.join(V4_DIR, "validation_v4_features.npz"), allow_pickle=True)
    y_val = df_val["label"].values

    # 1. v1.0 n-gram LR predictions on n=213
    v1_model = joblib.load(os.path.join(WORKSPACE, "models", "best_validation_model", "model_weights.joblib"))
    v1_tfidf = joblib.load(os.path.join(WORKSPACE, "models", "best_validation_model", "tfidf_vectorizer.joblib"))
    aac = np.array([[s.count(a) / len(s) for a in STD_AA] for s in df_val["sequence"]], dtype=np.float32)
    dpc = np.array([[sum(1 for i in range(len(s)-1) if s[i:i+2] == dp) / max(1, len(s)-1) for dp in DIPEPTIDES] for s in df_val["sequence"]], dtype=np.float32)
    tf = v1_tfidf.transform(df_val["sequence"]).toarray().astype(np.float32)
    p_v1 = v1_model.predict_proba(np.hstack([aac, dpc, tf]))[:, 1]

    # 2. ProtT5 + RBF SVM predictions on n=213
    pt5_svm = joblib.load(os.path.join(WORKSPACE, "models", "prott5_best", "classifier.joblib"))
    p_pt5 = pt5_svm.predict_proba(val_emb)[:, 1]

    # 3. v4.0 Full Stack & joint_mlp predictions on n=213
    v4_bundle = joblib.load(os.path.join(WORKSPACE, "models", "v4_stacking", "v4_stacking_bundle.joblib"))
    data_map = {
        "prott5": val_emb,
        "seq_motif": val_npz["seq_motif"].astype(np.float32),
        "ext_biophysics": val_npz["ext_biophysics"].astype(np.float32),
        "alphafold_3d": np.where(val_npz["alphafold_3d"][:, -1:] > 0.5, val_npz["alphafold_3d"][:, :7], np.nan).astype(np.float32),
        "gtex_brain": np.where(val_npz["gtex_brain"][:, -1:] > 0.5, val_npz["gtex_brain"][:, :7], np.nan).astype(np.float32),
        "subcellular": val_npz["subcellular"].astype(np.float32),
        "pathways": val_npz["pathways"].astype(np.float32),
        "domains": val_npz["domains"].astype(np.float32),
        "string_v4": val_npz["string_v4"].astype(np.float32),
    }
    blocks = []
    expert_probs = np.zeros((len(y_val), len(v4_bundle["expert_names"])), dtype=np.float32)
    for j, m in enumerate(v4_bundle["modality_keys"]):
        prep = v4_bundle["preprocessors"][m]
        x = prep["scaler"].transform(prep["imputer"].transform(data_map[m]))
        if prep.get("pca") is not None:
            x = prep["pca"].transform(x)
        blocks.append(x)
        expert_probs[:, j] = v4_bundle["experts"][m].predict_proba(x)[:, 1]

    X_joint = np.hstack(blocks)
    idx_xgb = len(v4_bundle["modality_keys"])
    idx_mlp = idx_xgb + 1
    expert_probs[:, idx_xgb] = v4_bundle["experts"]["joint_xgb"].predict_proba(X_joint)[:, 1]
    p_jmlp = v4_bundle["experts"]["joint_mlp"].predict_proba(X_joint)[:, 1]
    expert_probs[:, idx_mlp] = p_jmlp
    p_v4 = v4_bundle["calibrator"].predict(v4_bundle["meta_learner"].predict_proba(expert_probs)[:, 1])

    models_213 = [
        ("v1.0 N-Gram LR", p_v1, "#64748b", ":"),
        ("ProtT5 + RBF SVM", p_pt5, "#2563eb", "-."),
        ("v4.0 Full Stack (400-d)", p_v4, "#0d9488", "-"),
        ("v4.0 Joint MLP (400-d)", p_jmlp, "#d97706", "--"),
    ]

    # Figure 1: roc_curves.png (n=213)
    fig, ax = plt.subplots(figsize=(3.5, 2.85))
    for name, probs, col, ls in models_213:
        fpr, tpr, _ = roc_curve(y_val, probs)
        roc_a = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=col, linestyle=ls, lw=1.5, label=f"{name} ({roc_a:.3f})")
    ax.plot([0, 1], [0, 1], color="#cbd5e1", linestyle="--", lw=1.0)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Validation ROC Curves (n = 213)")
    ax.grid(True)
    ax.legend(loc="lower right", frameon=True)
    save_ieee(fig, "roc_curves.png")

    # Figure 2: pr_curves.png (n=213)
    fig, ax = plt.subplots(figsize=(3.5, 2.85))
    for name, probs, col, ls in models_213:
        prec, rec, _ = precision_recall_curve(y_val, probs)
        ap = average_precision_score(y_val, probs)
        ax.plot(rec, prec, color=col, linestyle=ls, lw=1.5, label=f"{name} ({ap:.3f})")
    ax.axhline(y_val.mean(), color="#cbd5e1", linestyle="--", lw=1.0, label=f"Baseline ({y_val.mean():.2f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Validation Precision-Recall Curves (n = 213)")
    ax.set_ylim(0.35, 1.02)
    ax.grid(True)
    ax.legend(loc="lower left", frameon=True)
    save_ieee(fig, "pr_curves.png")

    # Figure 3: calibration_curve.png (n=213)
    fig, ax = plt.subplots(figsize=(3.5, 2.85))
    ax.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", lw=1.0, label="Perfectly Calibrated")
    for name, probs, col, ls in models_213:
        frac_pos, mean_pred = calibration_curve(y_val, probs, n_bins=8, strategy="uniform")
        ax.plot(mean_pred, frac_pos, marker="o", markersize=3.5, color=col, linestyle=ls, lw=1.3, label=name)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Fraction of Positives")
    ax.set_title("Reliability / Calibration Curves (n = 213)")
    ax.grid(True)
    ax.legend(loc="upper left", frameon=True)
    save_ieee(fig, "calibration_curve.png")

    # Figure 4: roc_pr_n61.png (n=61 causal cohort, incl. v3.0 saved model)
    ot_50 = set(df_ot[df_ot["globalScore"] >= 0.50]["symbol"])
    is_causal_pos = (df_v1["label"] == 1) & (df_v1["gene"].isin(ot_50) | (df_v1["uniprot_alzheimer_annotation"] == True))
    is_clean_ctrl = (df_v1["label"] == 0) & (~df_v1["gene"].isin(df_ot["symbol"]))
    causal_ids = set(df_v1.loc[is_causal_pos | is_clean_ctrl, "sample_id"])
    mask_61 = np.array([sid in causal_ids for sid in df_val["sample_id"]])
    y_61 = y_val[mask_61]

    # Load v3.0 saved XGBoost & scalers
    v3_xgb = joblib.load(os.path.join(WORKSPACE, "models", "interactome_dna_v3", "interactome_dna_xgb_best.joblib"))
    v3_sc_dna = joblib.load(os.path.join(WORKSPACE, "models", "interactome_dna_v3", "scaler_dna.joblib"))
    v3_sc_str = joblib.load(os.path.join(WORKSPACE, "models", "interactome_dna_v3", "scaler_string.joblib"))
    with open(os.path.join(WORKSPACE, "data", "interim", "v4_cache", "string_ad_v4_scores.json"), "r") as f:
        raw_str = json.load(f)
    str_map = {(k.split("|")[0], k.split("|")[1]): v for k, v in raw_str.items()}
    df_61 = df_val[mask_61].merge(df_v1[["sample_id", "gene"]], on="sample_id", how="left")
    dna_61 = v3_sc_dna.transform(np.array([extract_v3_dna(s) for s in df_61["sequence"]], dtype=np.float32))
    str_61_raw = []
    for g in df_61["gene"]:
        gg = str(g).upper() if isinstance(g, str) else ""
        sc = [str_map.get((gg, s), 0.0) for s in SEEDS_V3]
        str_61_raw.append(sc + [max(sc), float(np.mean(sc))])
    str_61 = v3_sc_str.transform(np.array(str_61_raw, dtype=np.float32))
    X_v3_61 = np.hstack([val_emb[mask_61], 0.15 * dna_61, 0.35 * str_61])
    p_v3_61 = v3_xgb.predict_proba(X_v3_61)[:, 1]

    # 4b. Load v4.0 Curated bundle for n=61 causal cohort & Panel D
    v4_cur = joblib.load(os.path.join(WORKSPACE, "models", "v4_curated", "v4_curated_bundle.joblib"))
    cur_blocks = []
    cur_exp = np.zeros((len(y_61), len(v4_cur["expert_names"])), dtype=np.float32)
    for j, m in enumerate(v4_cur["modality_keys"]):
        prep = v4_cur["preprocessors"][m]
        x = prep["scaler"].transform(prep["imputer"].transform(data_map[m][mask_61]))
        if prep.get("pca") is not None:
            x = prep["pca"].transform(x)
        cur_blocks.append(x)
        cur_exp[:, j] = v4_cur["experts"][m].predict_proba(x)[:, 1]
    X_cur_j = np.hstack(cur_blocks)
    cur_exp[:, len(v4_cur["modality_keys"])] = v4_cur["experts"]["joint_xgb"].predict_proba(X_cur_j)[:, 1]
    cur_exp[:, len(v4_cur["modality_keys"]) + 1] = v4_cur["experts"]["joint_mlp"].predict_proba(X_cur_j)[:, 1]
    p_v4_cur_61 = v4_cur["calibrator"].predict(v4_cur["meta_learner"].predict_proba(cur_exp)[:, 1])

    models_61 = [
        ("v1.0 LR", p_v1[mask_61], "#64748b", ":"),
        ("ProtT5 + SVM", p_pt5[mask_61], "#2563eb", "-."),
        ("v3.0 XGBoost", p_v3_61, "#7c3aed", "--"),
        ("v4.0 Curated", p_v4_cur_61, "#0d9488", "-"),
    ]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.8))
    for name, pr, col, ls in models_61:
        fpr, tpr, _ = roc_curve(y_61, pr)
        ax1.plot(fpr, tpr, color=col, linestyle=ls, lw=1.5, label=f"{name} ({auc(fpr, tpr):.3f})")
        prec, rec, _ = precision_recall_curve(y_61, pr)
        ax2.plot(rec, prec, color=col, linestyle=ls, lw=1.5, label=f"{name} ({average_precision_score(y_61, pr):.3f})")
    ax1.plot([0, 1], [0, 1], color="#cbd5e1", linestyle="--", lw=1.0)
    ax1.set_title("A. Causal Cohort ROC (n = 61)")
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.grid(True)
    ax1.legend(loc="lower right", frameon=True)

    ax2.axhline(y_61.mean(), color="#cbd5e1", linestyle="--", lw=1.0)
    ax2.set_title("B. Causal Cohort Precision-Recall (n = 61)")
    ax2.set_xlabel("Recall")
    ax2.set_ylabel("Precision")
    ax2.grid(True)
    ax2.legend(loc="lower left", frameon=True)
    plt.tight_layout()
    save_ieee(fig, "roc_pr_n61.png")

    # Figure 5: training_curves.png (saved CNN & CNN+BiLSTM histories)
    hist_files = [
        ("1D-CNN (L=1500)", os.path.join(WORKSPACE, "models", "cnn", "history_fixed_l1500.json"), "#2563eb"),
        ("Chunked CNN (W=512)", os.path.join(WORKSPACE, "models", "cnn", "history_chunked_w512.json"), "#0d9488"),
        ("CNN+BiLSTM", os.path.join(WORKSPACE, "models", "advanced", "history_cnn_bilstm.json"), "#d97706"),
    ]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.5, 4.8))
    for name, hp, col in hist_files:
        with open(hp, "r") as f:
            h = json.load(f)
        ep = np.arange(1, len(h["train_loss"]) + 1)
        ax1.plot(ep, h["train_loss"], color=col, linestyle="-", lw=1.3, label=f"{name} Train")
        ax1.plot(ep, h["val_loss"], color=col, linestyle="--", lw=1.3, label=f"{name} Val")
        ax2.plot(ep, h["val_roc_auc"], color=col, linestyle="-", marker="o", markersize=2.5, lw=1.3, label=name)
    ax1.set_title("A. Saved Neural Training vs. Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.grid(True)
    ax1.legend(loc="upper right", ncol=2, fontsize=5.5, frameon=True)

    ax2.set_title("B. Validation ROC-AUC Across Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation ROC-AUC")
    ax2.grid(True)
    ax2.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    save_ieee(fig, "training_curves.png")

    # Figure 6: embedding_projection.png (Deterministic 2D PCA of validation ProtT5-XL)
    pca2 = PCA(n_components=2, random_state=42)
    coords = pca2.fit_transform(val_emb)
    var = pca2.explained_variance_ratio_ * 100.0
    fig, ax = plt.subplots(figsize=(3.5, 2.85))
    ax.scatter(coords[y_val == 0, 0], coords[y_val == 0, 1], s=14, alpha=0.65, color="#64748b", label="Control (n=107)")
    ax.scatter(coords[y_val == 1, 0], coords[y_val == 1, 1], s=14, alpha=0.70, color="#2563eb", label="AD-Associated (n=106)")
    ax.scatter(coords[mask_61 & (y_val == 1), 0], coords[mask_61 & (y_val == 1), 1], s=36, facecolors="none", edgecolors="#dc2626", lw=1.1, label="Causal AD (n=14)")
    ax.set_xlabel(f"PC1 ({var[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({var[1]:.1f}% var)")
    ax.set_title("ProtT5-XL 2D PCA Projection (Val n = 213)")
    ax.grid(True)
    ax.legend(loc="best", frameon=True)
    save_ieee(fig, "embedding_projection.png")

    # Figure 7: confusion_matrices.png (2x2 IEEE single-column grid at threshold=0.50)
    cm_specs = [
        ("A. v1.0 LR (n=213)", y_val, (p_v1 >= 0.50).astype(int)),
        ("B. ProtT5+SVM (n=213)", y_val, (p_pt5 >= 0.50).astype(int)),
        ("C. v4.0 Stack (n=213)", y_val, (p_v4 >= 0.50).astype(int)),
        ("D. v4.0 Curated (n=61)", y_61, (p_v4_cur_61 >= 0.50).astype(int)),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.55))
    for ax, (title, yt, yp) in zip(axes.ravel(), cm_specs):
        cm = confusion_matrix(yt, yp)
        ax.imshow(cm, cmap="Blues", aspect="auto")
        thresh = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center",
                        fontsize=8, fontweight="bold",
                        color="white" if cm[r, c] > thresh else "#0f172a")
        ax.set_title(title, fontsize=7.5, pad=3)
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Ctrl", "AD"], fontsize=6.5)
        ax.set_yticklabels(["Ctrl", "AD"], fontsize=6.5)
        ax.set_xlabel("Predicted", fontsize=7)
        ax.set_ylabel("True", fontsize=7)
    plt.tight_layout()
    save_ieee(fig, "confusion_matrices.png")


if __name__ == "__main__":
    main()
