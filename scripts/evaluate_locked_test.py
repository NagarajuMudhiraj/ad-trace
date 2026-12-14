"""
scripts/evaluate_locked_test.py
One-time locked test set (data/modeling/test_model.csv, n=213) evaluation script
for AD-TRACE Tasks C & D.

Prerequisite:
- data/modeling/embeddings/prott5/test_embeddings.npy (generated via Colab notebook)
- data/modeling/v4_features/test_v4_features.npz (extracted via extract_multimodal_v4_features.py --splits test)

Frozen models & thresholds (all evaluated at threshold = 0.50, zero retuning):
1. v1.0 n-gram LR (models/best_validation_model/model_weights.joblib)
2. ProtT5 + RBF SVM (models/prott5_best/classifier.joblib)
3. Full v4.0 400-d stack (models/v4_stacking/v4_stacking_bundle.joblib)
4. v4.0 joint_mlp expert (inside v4_stacking_bundle.joblib)
"""

import os
import sys
import json
import time
import math
import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, matthews_corrcoef,
    brier_score_loss, confusion_matrix
)

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, WORKSPACE)

DATA_PROCESSED = os.path.join(WORKSPACE, "data", "processed")
DATA_MODELING = os.path.join(WORKSPACE, "data", "modeling")
EMB_DIR = os.path.join(DATA_MODELING, "embeddings", "prott5")
V4_DIR = os.path.join(DATA_MODELING, "v4_features")
OUT_DIR = os.path.join(WORKSPACE, "reports", "completion")
os.makedirs(OUT_DIR, exist_ok=True)

STD_AA = sorted(list("ACDEFGHIKLMNPQRSTVWY"))
DIPEPTIDES = [a1 + a2 for a1 in STD_AA for a2 in STD_AA]


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def compute_all_metrics(y_true, probs, threshold=0.50):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    lo, hi = wilson_ci(int(tp + tn), len(y_true))
    return {
        "n": int(len(y_true)),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, preds)),
        "acc_ci_95": [round(lo, 4), round(hi, 4)],
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "sensitivity": float(recall_score(y_true, preds, zero_division=0)),
        "specificity": float(tn / (tn + fp) if (tn + fp) > 0 else 0.0),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "mcc": float(matthews_corrcoef(y_true, preds)),
        "brier": float(brier_score_loss(y_true, probs)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def delong_roc_test(y_true, probs_a, probs_b):
    """Two-sided DeLong test comparing paired ROC-AUCs (Sun & Xu, 2014 fast implementation)."""
    y_true = np.asarray(y_true)
    pos = y_true == 1
    neg = y_true == 0
    m, n = int(pos.sum()), int(neg.sum())

    def _placements(scores):
        sp = scores[pos][:, None]
        sn = scores[neg][None, :]
        cmp = (sp > sn).astype(float) + 0.5 * (sp == sn).astype(float)
        v10 = cmp.mean(axis=1)
        v01 = cmp.mean(axis=0)
        auc_val = v10.mean()
        return auc_val, v10, v01

    auc_a, v10_a, v01_a = _placements(probs_a)
    auc_b, v10_b, v01_b = _placements(probs_b)

    s10 = np.cov(v10_a, v10_b) / m
    s01 = np.cov(v01_a, v01_b) / n
    cov = s10 + s01
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return {"auc_a": float(auc_a), "auc_b": float(auc_b), "z": 0.0, "p_value": 1.0}
    z = (auc_a - auc_b) / math.sqrt(var)
    p = float(2.0 * norm.sf(abs(z)))
    return {"auc_a": float(auc_a), "auc_b": float(auc_b), "z": float(z), "p_value": p}


def mcnemar_exact_test(y_true, probs_a, probs_b, threshold=0.50):
    from scipy.stats import binomtest
    ca = (probs_a >= threshold).astype(int) == y_true
    cb = (probs_b >= threshold).astype(int) == y_true
    n01 = int((~ca & cb).sum())  # A wrong, B right
    n10 = int((ca & ~cb).sum())  # A right, B wrong
    n_disc = n01 + n10
    p_val = float(binomtest(min(n01, n10), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {"a_right_b_wrong": n10, "a_wrong_b_right": n01, "p_value": p_val}


def main():
    test_emb_path = os.path.join(EMB_DIR, "test_embeddings.npy")
    test_v4_path = os.path.join(V4_DIR, "test_v4_features.npz")
    if not os.path.exists(test_emb_path):
        raise FileNotFoundError(f"Missing {test_emb_path}. Run reports/completion/extract_test_prott5_colab.ipynb first.")
    if not os.path.exists(test_v4_path):
        raise FileNotFoundError(f"Missing {test_v4_path}. Run: python scripts/extract_multimodal_v4_features.py --splits test")

    df_test = pd.read_csv(os.path.join(DATA_MODELING, "test_model.csv"))
    y_test = df_test["label"].values
    test_emb = np.load(test_emb_path).astype(np.float32)
    test_npz = np.load(test_v4_path, allow_pickle=True)

    # 1. v1.0 n-gram LR
    t0 = time.perf_counter()
    v1_model = joblib.load(os.path.join(WORKSPACE, "models", "best_validation_model", "model_weights.joblib"))
    v1_tfidf = joblib.load(os.path.join(WORKSPACE, "models", "best_validation_model", "tfidf_vectorizer.joblib"))
    aac = np.array([[s.count(a) / len(s) for a in STD_AA] for s in df_test["sequence"]], dtype=np.float32)
    dpc = np.array([[sum(1 for i in range(len(s)-1) if s[i:i+2] == dp) / max(1, len(s)-1) for dp in DIPEPTIDES] for s in df_test["sequence"]], dtype=np.float32)
    tf = v1_tfidf.transform(df_test["sequence"]).toarray().astype(np.float32)
    X_v1 = np.hstack([aac, dpc, tf])
    p_v1 = v1_model.predict_proba(X_v1)[:, 1]
    lat_v1 = (time.perf_counter() - t0) / len(df_test)

    # 2. ProtT5 + RBF SVM
    t0 = time.perf_counter()
    pt5_svm = joblib.load(os.path.join(WORKSPACE, "models", "prott5_best", "classifier.joblib"))
    p_pt5 = pt5_svm.predict_proba(test_emb)[:, 1]
    lat_pt5 = (time.perf_counter() - t0) / len(df_test)

    # 3. Full v4.0 stack + joint_mlp
    t0 = time.perf_counter()
    v4_bundle = joblib.load(os.path.join(WORKSPACE, "models", "v4_stacking", "v4_stacking_bundle.joblib"))
    data_map = {
        "prott5": test_emb,
        "seq_motif": test_npz["seq_motif"].astype(np.float32),
        "ext_biophysics": test_npz["ext_biophysics"].astype(np.float32),
        "alphafold_3d": np.where(test_npz["alphafold_3d"][:, -1:] > 0.5, test_npz["alphafold_3d"][:, :7], np.nan).astype(np.float32),
        "gtex_brain": np.where(test_npz["gtex_brain"][:, -1:] > 0.5, test_npz["gtex_brain"][:, :7], np.nan).astype(np.float32),
        "subcellular": test_npz["subcellular"].astype(np.float32),
        "pathways": test_npz["pathways"].astype(np.float32),
        "domains": test_npz["domains"].astype(np.float32),
        "string_v4": test_npz["string_v4"].astype(np.float32),
    }
    blocks = []
    expert_probs = np.zeros((len(y_test), len(v4_bundle["expert_names"])), dtype=np.float32)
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
    p_jxgb = v4_bundle["experts"]["joint_xgb"].predict_proba(X_joint)[:, 1]
    p_jmlp = v4_bundle["experts"]["joint_mlp"].predict_proba(X_joint)[:, 1]
    expert_probs[:, idx_xgb] = p_jxgb
    expert_probs[:, idx_mlp] = p_jmlp

    meta_p = v4_bundle["meta_learner"].predict_proba(expert_probs)[:, 1]
    p_v4 = v4_bundle["calibrator"].predict(meta_p)
    lat_v4 = (time.perf_counter() - t0) / len(df_test)

    # 4. v4.0 Curated stack (trained on n=281 clean causal set, zero refitting)
    cur_path = os.path.join(WORKSPACE, "models", "v4_curated", "v4_curated_bundle.joblib")
    p_v4_cur = None
    if os.path.exists(cur_path):
        v4_cur = joblib.load(cur_path)
        cur_blocks = []
        cur_exp = np.zeros((len(y_test), len(v4_cur["expert_names"])), dtype=np.float32)
        for j, m in enumerate(v4_cur["modality_keys"]):
            prep = v4_cur["preprocessors"][m]
            x = prep["scaler"].transform(prep["imputer"].transform(data_map[m]))
            if prep.get("pca") is not None:
                x = prep["pca"].transform(x)
            cur_blocks.append(x)
            cur_exp[:, j] = v4_cur["experts"][m].predict_proba(x)[:, 1]
        X_cur_j = np.hstack(cur_blocks)
        cur_exp[:, len(v4_cur["modality_keys"])] = v4_cur["experts"]["joint_xgb"].predict_proba(X_cur_j)[:, 1]
        cur_exp[:, len(v4_cur["modality_keys"]) + 1] = v4_cur["experts"]["joint_mlp"].predict_proba(X_cur_j)[:, 1]
        p_v4_cur = v4_cur["calibrator"].predict(v4_cur["meta_learner"].predict_proba(cur_exp)[:, 1])

    # Save per-protein predictions
    df_preds = pd.DataFrame({
        "sample_id": df_test["sample_id"],
        "label": y_test,
        "prob_v1_lr": p_v1,
        "prob_prott5_rbf_svm": p_pt5,
        "prob_v4_stack": p_v4,
        "prob_v4_joint_mlp": p_jmlp,
        **({"prob_v4_curated": p_v4_cur} if p_v4_cur is not None else {}),
    })
    df_preds.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False)

    # High-evidence test subset (same rule as v3.0: OT >= 0.50 or KW-0026 vs ~OT)
    df_v1 = pd.read_csv(os.path.join(DATA_PROCESSED, "Alzheimer_Protein_Sequence_Dataset_v1.0.csv"))
    df_ot = pd.read_csv(os.path.join(WORKSPACE, "OT-MONDO_0004975-associated-targets-10_7_2026-v26_09.tsv"), sep="\t")
    ot_50 = set(df_ot[df_ot["globalScore"] >= 0.50]["symbol"])
    is_causal_pos = (df_v1["label"] == 1) & (df_v1["gene"].isin(ot_50) | (df_v1["uniprot_alzheimer_annotation"] == True))
    is_clean_ctrl = (df_v1["label"] == 0) & (~df_v1["gene"].isin(df_ot["symbol"]))
    causal_ids = set(df_v1.loc[is_causal_pos | is_clean_ctrl, "sample_id"])
    mask_causal = np.array([sid in causal_ids for sid in df_test["sample_id"]])

    models_probs = {
        "v1_ngram_lr": p_v1,
        "prott5_rbf_svm": p_pt5,
        "v4_full_stack": p_v4,
        "v4_joint_mlp": p_jmlp,
        **({"v4_curated": p_v4_cur} if p_v4_cur is not None else {}),
    }
    results = {
        "full_test_213": {k: compute_all_metrics(y_test, p, 0.50) for k, p in models_probs.items()},
        "causal_test_subset": {k: compute_all_metrics(y_test[mask_causal], p[mask_causal], 0.50) for k, p in models_probs.items()},
        "latency_sec_per_protein": {"v1_ngram_lr": lat_v1, "prott5_rbf_svm": lat_pt5, "v4_full_stack": lat_v4},
        "stats_vs_prott5_rbf_svm": {
            "v4_full_stack": {
                "delong": delong_roc_test(y_test, p_v4, p_pt5),
                "mcnemar": mcnemar_exact_test(y_test, p_v4, p_pt5, 0.50),
            },
            "v4_joint_mlp": {
                "delong": delong_roc_test(y_test, p_jmlp, p_pt5),
                "mcnemar": mcnemar_exact_test(y_test, p_jmlp, p_pt5, 0.50),
            },
        },
    }
    with open(os.path.join(OUT_DIR, "test_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
