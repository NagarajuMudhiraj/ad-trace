"""
scripts/train_v4_stacking.py
AD-TRACE v4.0: Modality-Balanced Late-Fusion Stacking Ensemble + Ablation.

Solves the dimensionality imbalance where 1,024-d ProtT5 drowned out 74-d
structural/transcriptomic/interactome modalities:
1. Per-Modality Experts (5 independent calibrated OOF probabilities):
   - prott5       (1,024-d -> PCA(48) -> RBF-SVC)
   - seq_motif    (40-d    -> XGBoost)
   - alphafold_3d (7-d     -> XGBoost, fold-median imputed)
   - gtex_brain   (7-d     -> XGBoost, fold-median imputed)
   - string_v4    (20-d    -> XGBoost)
2. Joint Balanced Models (122-d = 48 ProtT5-PCA + 40 seq + 7 AF + 7 GTEx + 20 STRING):
   - joint_xgb (XGBoost)
   - joint_mlp (MLPClassifier)
3. Level-2 Meta-Learner:
   - LogisticRegression on OOF probabilities + IsotonicRegression calibration.
"""

import os
import json
import math
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.calibration import IsotonicRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, average_precision_score,
    matthews_corrcoef, brier_score_loss, confusion_matrix
)

np.random.seed(42)

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PROCESSED = os.path.join(WORKSPACE, "data", "processed")
DATA_MODELING = os.path.join(WORKSPACE, "data", "modeling")
V4_DIR = os.path.join(DATA_MODELING, "v4_features")
EMB_DIR = os.path.join(DATA_MODELING, "embeddings", "prott5")
MODELS_DIR = os.path.join(WORKSPACE, "models", "v4_stacking")
REPORTS_DIR = os.path.join(WORKSPACE, "reports")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_metrics(y_true, probs, threshold=0.50):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    acc = accuracy_score(y_true, preds)
    ci_lo, ci_hi = wilson_ci(int(tp + tn), len(y_true))
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(acc),
        "acc_ci_95": f"{ci_lo*100:.2f}%-{ci_hi*100:.2f}%",
        "balanced_accuracy": float(balanced_accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "sensitivity": float(recall_score(y_true, preds, zero_division=0)),
        "specificity": float(tn / (tn + fp) if (tn + fp) > 0 else 0.0),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "brier": float(brier_score_loss(y_true, probs)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def load_v4_split(split_name: str, emb_file: str):
    npz = np.load(os.path.join(V4_DIR, f"{split_name}_v4_features.npz"), allow_pickle=True)
    emb = np.load(os.path.join(EMB_DIR, emb_file))
    assert len(npz["sample_id"]) == len(emb), f"Length mismatch in {split_name}"
    return {
        "sample_id": npz["sample_id"],
        "y": npz["label"].astype(int),
        "cluster_id": npz["cluster_id"],
        "prott5": emb.astype(np.float32),
        "seq_motif": npz["seq_motif"].astype(np.float32),
        "ext_biophysics": npz["ext_biophysics"].astype(np.float32),
        "alphafold_3d": np.where(npz["alphafold_3d"][:, -1:] > 0.5, npz["alphafold_3d"][:, :7], np.nan).astype(np.float32),
        "gtex_brain": np.where(npz["gtex_brain"][:, -1:] > 0.5, npz["gtex_brain"][:, :7], np.nan).astype(np.float32),
        "string_v4": npz["string_v4"].astype(np.float32),
        "subcellular": npz["subcellular"].astype(np.float32),
        "pathways": npz["pathways"].astype(np.float32),
        "domains": npz["domains"].astype(np.float32),
    }


def _make_expert(modality: str):
    if modality == "prott5":
        return SVC(C=2.0, kernel="rbf", probability=True, random_state=42)
    return XGBClassifier(
        n_estimators=140, max_depth=3, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.85, reg_alpha=0.5, reg_lambda=2.0,
        random_state=42, eval_metric="logloss", n_jobs=4
    )


def _fit_transform_block(X_tr, X_te, is_prott5: bool):
    imp = SimpleImputer(strategy="median")
    X_tr_i = imp.fit_transform(X_tr)
    X_te_i = imp.transform(X_te)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr_i)
    X_te_s = sc.transform(X_te_i)
    pca = None
    if is_prott5:
        pca = PCA(n_components=min(280, X_tr_s.shape[0] - 1, X_tr_s.shape[1]), random_state=42)
        X_tr_s = pca.fit_transform(X_tr_s)
        X_te_s = pca.transform(X_te_s)
    return X_tr_s, X_te_s, {"imputer": imp, "scaler": sc, "pca": pca}


def fit_late_fusion_stacking(tr_dict, val_dict, modality_keys):
    y_tr = tr_dict["y"]
    clusters_tr = tr_dict["cluster_id"]
    sgkf = StratifiedGroupKFold(n_splits=5)

    expert_names = list(modality_keys) + (["joint_xgb", "joint_mlp"] if len(modality_keys) > 1 else [])
    oof_probs = np.zeros((len(y_tr), len(expert_names)), dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(y_tr)), y_tr, groups=clusters_tr)):
        tr_blocks, va_blocks = [], []
        for j, m in enumerate(modality_keys):
            X_m_tr, X_m_va, _ = _fit_transform_block(tr_dict[m][tr_idx], tr_dict[m][va_idx], is_prott5=(m == "prott5"))
            tr_blocks.append(X_m_tr)
            va_blocks.append(X_m_va)
            clf = _make_expert(m)
            clf.fit(X_m_tr, y_tr[tr_idx])
            oof_probs[va_idx, j] = clf.predict_proba(X_m_va)[:, 1]

        if len(modality_keys) > 1:
            X_j_tr = np.hstack(tr_blocks)
            X_j_va = np.hstack(va_blocks)
            j_xgb = XGBClassifier(
                n_estimators=200, max_depth=3, learning_rate=0.03,
                subsample=0.85, colsample_bytree=0.80, reg_alpha=0.3, reg_lambda=1.5,
                random_state=42, eval_metric="logloss", n_jobs=4
            )
            j_xgb.fit(X_j_tr, y_tr[tr_idx])
            oof_probs[va_idx, len(modality_keys)] = j_xgb.predict_proba(X_j_va)[:, 1]

            j_mlp = MLPClassifier(hidden_layer_sizes=(96, 48), alpha=0.8, max_iter=350, early_stopping=True, random_state=42)
            j_mlp.fit(X_j_tr, y_tr[tr_idx])
            oof_probs[va_idx, len(modality_keys) + 1] = j_mlp.predict_proba(X_j_va)[:, 1]

    meta = LogisticRegression(C=1.0, random_state=42)
    meta.fit(oof_probs, y_tr)
    oof_meta = meta.predict_proba(oof_probs)[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(oof_meta, y_tr)

    # Final fit on full training split
    preprocessors = {}
    experts = {}
    tr_blocks_full, val_blocks_full = [], []
    val_expert_probs = np.zeros((len(val_dict["y"]), len(expert_names)), dtype=np.float32)

    for j, m in enumerate(modality_keys):
        X_m_tr, X_m_va, prep = _fit_transform_block(tr_dict[m], val_dict[m], is_prott5=(m == "prott5"))
        preprocessors[m] = prep
        tr_blocks_full.append(X_m_tr)
        val_blocks_full.append(X_m_va)
        clf = _make_expert(m)
        clf.fit(X_m_tr, y_tr)
        experts[m] = clf
        val_expert_probs[:, j] = clf.predict_proba(X_m_va)[:, 1]

    if len(modality_keys) > 1:
        X_j_tr = np.hstack(tr_blocks_full)
        X_j_va = np.hstack(val_blocks_full)
        j_xgb = XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.03,
            subsample=0.85, colsample_bytree=0.80, reg_alpha=0.3, reg_lambda=1.5,
            random_state=42, eval_metric="logloss", n_jobs=4
        )
        j_xgb.fit(X_j_tr, y_tr)
        experts["joint_xgb"] = j_xgb
        val_expert_probs[:, len(modality_keys)] = j_xgb.predict_proba(X_j_va)[:, 1]

        j_mlp = MLPClassifier(hidden_layer_sizes=(96, 48), alpha=0.8, max_iter=350, early_stopping=True, random_state=42)
        j_mlp.fit(X_j_tr, y_tr)
        experts["joint_mlp"] = j_mlp
        val_expert_probs[:, len(modality_keys) + 1] = j_mlp.predict_proba(X_j_va)[:, 1]

    val_meta = meta.predict_proba(val_expert_probs)[:, 1]
    val_cal = iso.predict(val_meta)

    bundle = {
        "architecture": "modality_balanced_late_fusion_v4",
        "modality_keys": list(modality_keys),
        "expert_names": expert_names,
        "preprocessors": preprocessors,
        "experts": experts,
        "meta_learner": meta,
        "calibrator": iso,
        "balanced_dims": int(sum(b.shape[1] for b in tr_blocks_full)),
    }
    return val_cal, val_expert_probs, bundle


def main():
    print("=" * 80)
    print("AD-TRACE v4.0: MODALITY-BALANCED LATE-FUSION STACKING & ABLATION")
    print("=" * 80)

    tr = load_v4_split("train", "train_embeddings.npy")
    val = load_v4_split("validation", "validation_embeddings.npy")

    ablation_configs = [
        ("1. ProtT5-XL Only (PCA-280)", ["prott5"]),
        ("2. ProtT5 + AD Motifs & Ext Biophysics", ["prott5", "seq_motif", "ext_biophysics"]),
        ("3. ProtT5 + Seq + AlphaFold 3D", ["prott5", "seq_motif", "ext_biophysics", "alphafold_3d"]),
        ("4. ProtT5 + Seq + 3D + GTEx Brain", ["prott5", "seq_motif", "ext_biophysics", "alphafold_3d", "gtex_brain"]),
        ("5. ProtT5 + Seq + 3D + GTEx + Subcell/Pathways/Domains", ["prott5", "seq_motif", "ext_biophysics", "alphafold_3d", "gtex_brain", "subcellular", "pathways", "domains"]),
        ("6. Full 400-d Multi-Omics (+ 4-Pathway STRING)", ["prott5", "seq_motif", "ext_biophysics", "alphafold_3d", "gtex_brain", "subcellular", "pathways", "domains", "string_v4"]),
    ]

    ablation_rows = []
    best_bundle = None
    best_val_probs = None
    best_expert_probs = None

    for label, keys in ablation_configs:
        val_cal, val_exp, bundle = fit_late_fusion_stacking(tr, val, keys)
        m_val = compute_metrics(val["y"], val_cal, threshold=0.50)
        m_val["configuration"] = label
        m_val["dims"] = bundle["balanced_dims"]
        ablation_rows.append(m_val)
        print(f"  {label:48s} | Val Acc: {m_val['accuracy']*100:5.2f}% | AUC: {m_val['roc_auc']:.4f} | MCC: {m_val['mcc']:.4f} | Brier: {m_val['brier']:.4f}")
        best_bundle = bundle
        best_val_probs = val_cal
        best_expert_probs = val_exp

    # Print individual modality expert AUCs on n=213 validation
    print("\nPer-Modality Expert Standalone AUCs (Validation n=213):")
    expert_aucs = {}
    for j, ename in enumerate(best_bundle["expert_names"]):
        auc_e = float(roc_auc_score(val["y"], best_expert_probs[:, j]))
        expert_aucs[ename] = auc_e
        print(f"  - {ename:14s}: ROC-AUC = {auc_e:.4f}")

    # Save ablation table
    df_abl = pd.DataFrame(ablation_rows)
    df_abl.to_csv(os.path.join(REPORTS_DIR, "v4_ablation_comparison.csv"), index=False)

    # Evaluate on n=61 Causal Cohort
    df_v1 = pd.read_csv(os.path.join(DATA_PROCESSED, "Alzheimer_Protein_Sequence_Dataset_v1.0.csv"))
    df_ot = pd.read_csv(os.path.join(WORKSPACE, "OT-MONDO_0004975-associated-targets-10_7_2026-v26_09.tsv"), sep="\t")
    ot_50 = set(df_ot[df_ot["globalScore"] >= 0.50]["symbol"])

    is_causal_pos = (df_v1["label"] == 1) & (df_v1["gene"].isin(ot_50) | (df_v1["uniprot_alzheimer_annotation"] == True))
    is_clean_ctrl = (df_v1["label"] == 0) & (~df_v1["gene"].isin(df_ot["symbol"]))
    causal_ids = set(df_v1.loc[is_causal_pos | is_clean_ctrl, "sample_id"])

    mask_61 = np.array([sid in causal_ids for sid in val["sample_id"]])
    m_61 = compute_metrics(val["y"][mask_61], best_val_probs[mask_61], threshold=0.50)

    print("\n" + "-" * 80)
    print(f"Full v4.0 Late-Fusion on Causal Cohort (n={m_61['n']}): Acc={m_61['accuracy']*100:.2f}% | AUC={m_61['roc_auc']:.4f} | MCC={m_61['mcc']:.4f} | Brier={m_61['brier']:.4f}")

    best_bundle["val_metrics_full"] = ablation_rows[-1]
    best_bundle["val_metrics_causal_61"] = m_61
    best_bundle["expert_aucs"] = expert_aucs
    best_bundle["meta_weights"] = {
        name: float(w) for name, w in zip(best_bundle["expert_names"], best_bundle["meta_learner"].coef_[0])
    }
    joblib.dump(best_bundle, os.path.join(MODELS_DIR, "v4_stacking_bundle.joblib"))

    manifest = {
        "version": "4.0.0-late-fusion",
        "balanced_dims": best_bundle["balanced_dims"],
        "expert_aucs": expert_aucs,
        "meta_weights": best_bundle["meta_weights"],
        "validation_full_213": ablation_rows[-1],
        "validation_causal_61": m_61,
    }
    with open(os.path.join(MODELS_DIR, "model_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    md_lines = [
        "# AD-TRACE v4.0 Modality-Balanced Late-Fusion Report",
        "",
        "## 1. Modality Ablation on Full Validation Cohort (n=213, Zero-Leakage MMseqs2 Split)",
        "",
        "| Configuration | Balanced Dims | Accuracy | 95% Wilson CI | Balanced Acc | Sensitivity | Specificity | ROC-AUC | PR-AUC | MCC | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ablation_rows:
        md_lines.append(
            f"| {r['configuration']} | {r['dims']} | **{r['accuracy']*100:.2f}%** | {r['acc_ci_95']} | "
            f"{r['balanced_accuracy']*100:.2f}% | {r['sensitivity']*100:.2f}% | {r['specificity']*100:.2f}% | "
            f"{r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['mcc']:.4f} | {r['brier']:.4f} |"
        )
    md_lines += [
        "",
        "## 2. Per-Modality Expert Standalone AUCs & Meta-Learner Weights (n=213)",
        "",
        "| Expert | Standalone ROC-AUC | Meta-Learner Weight |",
        "|---|---:|---:|",
    ]
    for ename in best_bundle["expert_names"]:
        md_lines.append(f"| `{ename}` | {expert_aucs[ename]:.4f} | {best_bundle['meta_weights'][ename]:+.4f} |")

    md_lines += [
        "",
        f"## 3. Causal Cohort Benchmark (n={m_61['n']}, Threshold=0.50 Calibrated)",
        f"- **Accuracy:** {m_61['accuracy']*100:.2f}% (95% CI: {m_61['acc_ci_95']})",
        f"- **ROC-AUC:** {m_61['roc_auc']:.4f} | **PR-AUC:** {m_61['pr_auc']:.4f} | **MCC:** {m_61['mcc']:.4f}",
        f"- **Sensitivity:** {m_61['sensitivity']*100:.2f}% | **Specificity:** {m_61['specificity']*100:.2f}% | **Brier:** {m_61['brier']:.4f}",
    ]
    with open(os.path.join(REPORTS_DIR, "v4_stacking_results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))


if __name__ == "__main__":
    main()
