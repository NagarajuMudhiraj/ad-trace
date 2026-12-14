"""
scripts/audit_update_metrics.py
Read-only evaluation script for PAPER_UPDATE.md (Tasks 1.3, 2.6, 3, and 4).
Zero retraining, zero retuning, zero threshold changes.
Saves raw output to reports/completion/update/update_audit.json.
"""

import os
import sys
import json
import math
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    brier_score_loss, confusion_matrix
)

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(WORKSPACE, "scripts"))

DATA_PROCESSED = os.path.join(WORKSPACE, "data", "processed")
DATA_MODELING = os.path.join(WORKSPACE, "data", "modeling")
EMB_DIR = os.path.join(DATA_MODELING, "embeddings", "prott5")
V4_DIR = os.path.join(DATA_MODELING, "v4_features")
OUT_DIR = os.path.join(WORKSPACE, "reports", "completion", "update")
os.makedirs(OUT_DIR, exist_ok=True)

STD_AA = sorted(list("ACDEFGHIKLMNPQRSTVWY"))
DIPEPTIDES = [a1 + a2 for a1 in STD_AA for a2 in STD_AA]
EXCLUDE_SEEDS = {"APOE", "CLU", "PICALM", "PSEN1", "PSEN2"}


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
    lo, hi = wilson_ci(int(tp + tn), len(y_true))
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, preds)),
        "acc_ci_95": f"{lo*100:.2f}%-{hi*100:.2f}%",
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


def predict_bundle(bundle, data_map):
    n = len(data_map["prott5"])
    blocks = []
    exp_probs = np.zeros((n, len(bundle["expert_names"])), dtype=np.float32)
    for j, m in enumerate(bundle["modality_keys"]):
        prep = bundle["preprocessors"][m]
        x = prep["scaler"].transform(prep["imputer"].transform(data_map[m]))
        if prep.get("pca") is not None:
            x = prep["pca"].transform(x)
        blocks.append(x)
        exp_probs[:, j] = bundle["experts"][m].predict_proba(x)[:, 1]
    X_joint = np.hstack(blocks)
    idx_xgb = len(bundle["modality_keys"])
    exp_probs[:, idx_xgb] = bundle["experts"]["joint_xgb"].predict_proba(X_joint)[:, 1]
    exp_probs[:, idx_xgb + 1] = bundle["experts"]["joint_mlp"].predict_proba(X_joint)[:, 1]
    meta_p = bundle["meta_learner"].predict_proba(exp_probs)[:, 1]
    return bundle["calibrator"].predict(meta_p), exp_probs[:, idx_xgb + 1]


def main():
    df_val = pd.read_csv(os.path.join(DATA_MODELING, "validation_model.csv"))
    df_v1 = pd.read_csv(os.path.join(DATA_PROCESSED, "Alzheimer_Protein_Sequence_Dataset_v1.0.csv"))
    df_ot = pd.read_csv(os.path.join(WORKSPACE, "OT-MONDO_0004975-associated-targets-10_7_2026-v26_09.tsv"), sep="\t")
    val_merged = df_val.merge(df_v1[["sample_id", "gene", "uniprot_alzheimer_annotation"]], on="sample_id", how="left")

    val_emb = np.load(os.path.join(EMB_DIR, "validation_embeddings.npy")).astype(np.float32)
    val_npz = np.load(os.path.join(V4_DIR, "validation_v4_features.npz"), allow_pickle=True)
    y_val = df_val["label"].values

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

    ot_50 = set(df_ot[df_ot["globalScore"] >= 0.50]["symbol"])
    is_causal_pos = (df_v1["label"] == 1) & (df_v1["gene"].isin(ot_50) | (df_v1["uniprot_alzheimer_annotation"] == True))
    is_clean_ctrl = (df_v1["label"] == 0) & (~df_v1["gene"].isin(df_ot["symbol"]))
    causal_ids = set(df_v1.loc[is_causal_pos | is_clean_ctrl, "sample_id"])
    mask_61 = np.array([sid in causal_ids for sid in df_val["sample_id"]])

    # Models
    v1_model = joblib.load(os.path.join(WORKSPACE, "models", "best_validation_model", "model_weights.joblib"))
    v1_tfidf = joblib.load(os.path.join(WORKSPACE, "models", "best_validation_model", "tfidf_vectorizer.joblib"))
    aac = np.array([[s.count(a) / len(s) for a in STD_AA] for s in df_val["sequence"]], dtype=np.float32)
    dpc = np.array([[sum(1 for i in range(len(s)-1) if s[i:i+2] == dp) / max(1, len(s)-1) for dp in DIPEPTIDES] for s in df_val["sequence"]], dtype=np.float32)
    tf = v1_tfidf.transform(df_val["sequence"]).toarray().astype(np.float32)
    p_v1 = v1_model.predict_proba(np.hstack([aac, dpc, tf]))[:, 1]

    pt5_svm = joblib.load(os.path.join(WORKSPACE, "models", "prott5_best", "classifier.joblib"))
    p_pt5 = pt5_svm.predict_proba(val_emb)[:, 1]

    v4_stack = joblib.load(os.path.join(WORKSPACE, "models", "v4_stacking", "v4_stacking_bundle.joblib"))
    p_v4_stack, p_v4_jmlp = predict_bundle(v4_stack, data_map)

    v4_cur = joblib.load(os.path.join(WORKSPACE, "models", "v4_curated", "v4_curated_bundle.joblib"))
    p_v4_cur, p_v4_cur_jmlp = predict_bundle(v4_cur, data_map)

    # Seed exclusion masks (Task 4)
    val_genes = val_merged["gene"].fillna("").str.upper().values
    in_seed_mask = np.array([g in EXCLUDE_SEEDS for g in val_genes])
    seeds_in_val = sorted(list(set(val_genes[in_seed_mask])))
    seeds_in_61 = sorted(list(set(val_genes[mask_61 & in_seed_mask])))
    non_seed_213 = ~in_seed_mask
    non_seed_61 = mask_61 & (~in_seed_mask)

    out = {
        "n213": {
            "v1_ngram_lr": compute_metrics(y_val, p_v1, 0.50),
            "prott5_rbf_svm": compute_metrics(y_val, p_pt5, 0.50),
            "v4_stack_400d": compute_metrics(y_val, p_v4_stack, 0.50),
            "v4_stack_joint_mlp": compute_metrics(y_val, p_v4_jmlp, 0.50),
            "v4_curated_172d": compute_metrics(y_val, p_v4_cur, 0.50),
        },
        "n61": {
            "v1_ngram_lr": compute_metrics(y_val[mask_61], p_v1[mask_61], 0.50),
            "prott5_rbf_svm": compute_metrics(y_val[mask_61], p_pt5[mask_61], 0.50),
            "v4_stack_400d": compute_metrics(y_val[mask_61], p_v4_stack[mask_61], 0.50),
            "v4_curated_172d": compute_metrics(y_val[mask_61], p_v4_cur[mask_61], 0.50),
        },
        "task4_seed_exclusion": {
            "seeds_found_in_213": seeds_in_val,
            "count_in_213": int(in_seed_mask.sum()),
            "seeds_found_in_61": seeds_in_61,
            "count_in_61": int((mask_61 & in_seed_mask).sum()),
            "v4_stack_213_no_seeds": compute_metrics(y_val[non_seed_213], p_v4_stack[non_seed_213], 0.50),
            "v4_stack_61_no_seeds": compute_metrics(y_val[non_seed_61], p_v4_stack[non_seed_61], 0.50),
            "v4_curated_213_no_seeds": compute_metrics(y_val[non_seed_213], p_v4_cur[non_seed_213], 0.50),
            "v4_curated_61_no_seeds": compute_metrics(y_val[non_seed_61], p_v4_cur[non_seed_61], 0.50),
        },
        "v4_curated_inspect": {
            "modality_keys": v4_cur["modality_keys"],
            "expert_names": v4_cur["expert_names"],
            "balanced_dims": v4_cur["balanced_dims"],
            "meta_weights": v4_cur["meta_weights"],
            "prott5_pca_n_components": int(v4_cur["preprocessors"]["prott5"]["pca"].n_components_),
        },
    }

    out_path = os.path.join(OUT_DIR, "update_audit.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
