"""
scripts/generate_v4_visualizations.py
Generates and updates publication-grade 300 DPI figures for AD-TRACE v4.0 (400-d)
from reports/v4_ablation_comparison.csv and models/v4_stacking/model_manifest.json:
- 1_benchmark_accuracy_comparison.png (updated with v4.0 400-d)
- 2_modality_contribution_comparison.png (updated with 6-stage 400-d ablation & expert AUCs)
- 9_v4_400d_feature_architecture.png (400-d feature breakdown)
- 10_v4_causal_benchmark_comparison.png (v4.0 0.9612 ROC-AUC vs v2.0 & v3.0)
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WORKSPACE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(WORKSPACE, "reports", "figures")
REPORTS_DIR = os.path.join(WORKSPACE, "reports")
MANIFEST_PATH = os.path.join(WORKSPACE, "models", "v4_stacking", "model_manifest.json")
CURATED_MANIFEST_PATH = os.path.join(WORKSPACE, "models", "v4_curated", "model_manifest.json")
ABLATION_CSV = os.path.join(REPORTS_DIR, "v4_ablation_comparison.csv")

os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cbd5e0"
plt.rcParams["axes.linewidth"] = 1.0
plt.rcParams["grid.color"] = "#e2e8f0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.7


def save_fig(fig, filename: str):
    out = os.path.join(FIG_DIR, filename)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved -> {out}")


def main():
    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    with open(CURATED_MANIFEST_PATH, "r", encoding="utf-8") as f:
        curated_manifest = json.load(f)
    df_abl = pd.read_csv(ABLATION_CSV)

    # 1. Master Benchmark Evolution (1_benchmark_accuracy_comparison.png)
    stages = [
        "v1.0 Classical\n(LR n-grams)",
        "v1.0 Deep\n(1D-CNN)",
        "v1.0 PLM\n(ProtT5+SVM)",
        "v2.0 Curated\n(ProtT5+Seq)",
        "v3.0 Multi-Modal\n(STRING+DNA+ProtT5)",
        "v4.0 Curated 400-d\n(11-Expert Stacking)",
    ]
    accs = [60.09, 59.15, 65.73, 85.90, 93.44, curated_manifest["validation_causal_61"]["accuracy"] * 100.0]
    aucs = [61.88, 61.86, 73.11, 88.68, 94.68, curated_manifest["validation_causal_61"]["roc_auc"] * 100.0]

    x = np.arange(len(stages))
    width = 0.36
    fig, ax = plt.subplots(figsize=(12, 5.5))
    b1 = ax.bar(x - width / 2, accs, width, label="Accuracy (%)", color="#2563eb", alpha=0.9)
    b2 = ax.bar(x + width / 2, aucs, width, label="ROC-AUC (×100)", color="#0d9488", alpha=0.9)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e293b"
            )

    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("AD-TRACE Benchmark Evolution: v1.0 Baseline to v4.0 400-d Multi-Omics Stacking", fontsize=13, fontweight="bold", pad=14)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=True)
    save_fig(fig, "1_benchmark_accuracy_comparison.png")

    # 2. Modality Contribution & Standalone Expert AUCs (2_modality_contribution_comparison.png)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    short_labels = [
        "1. ProtT5\n(280-d)",
        "2. +Motifs\n& Bioph.",
        "3. +AF 3D",
        "4. +GTEx\nBrain",
        "5. +GO/Dom\n/Pathway",
        "6. Full 400-d\n(+STRING)",
    ]
    ax1.plot(short_labels, df_abl["accuracy"] * 100, marker="o", lw=2.5, color="#2563eb", label="Validation Acc (%)")
    ax1.plot(short_labels, df_abl["roc_auc"] * 100, marker="s", lw=2.5, color="#0d9488", label="Validation ROC-AUC (×100)")
    for i, (a, u) in enumerate(zip(df_abl["accuracy"] * 100, df_abl["roc_auc"] * 100)):
        ax1.annotate(f"{a:.1f}%", (i, a), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8, color="#1d4ed8", fontweight="bold")
        ax1.annotate(f"{u:.1f}%", (i, u), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=8, color="#0f766e", fontweight="bold")
    ax1.set_ylim(55, 80)
    ax1.set_title("6-Stage 400-d Modality Ablation (Full Validation, n=213)", fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("Score (%)", fontsize=10, fontweight="bold")
    ax1.grid(True)
    ax1.legend(loc="lower right")

    expert_items = sorted(manifest["expert_aucs"].items(), key=lambda kv: kv[1])
    enames = [k for k, _ in expert_items]
    evals = [v for _, v in expert_items]
    colors = ["#0d9488" if "joint" in k else ("#2563eb" if k in ("prott5", "subcellular", "string_v4") else "#64748b") for k in enames]
    bars = ax2.barh(enames, evals, color=colors, alpha=0.9)
    ax2.axvline(0.50, color="#ef4444", linestyle="--", lw=1.2, label="Random (0.50)")
    for bar, v in zip(bars, evals):
        ax2.text(v + 0.008, bar.get_y() + bar.get_height() / 2, f"{v:.4f}", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0.45, 0.85)
    ax2.set_title("Per-Modality Expert Standalone ROC-AUC (n=213)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("ROC-AUC", fontsize=10, fontweight="bold")
    ax2.grid(axis="x")
    ax2.legend(loc="lower right")

    plt.tight_layout()
    save_fig(fig, "2_modality_contribution_comparison.png")

    # 3. 400-d Feature Architecture Breakdown (9_v4_400d_feature_architecture.png)
    groups = [
        "ProtT5-XL PLM (PCA)",
        "Physicochemical & Codon",
        "STRING v12 Interactome",
        "Pathway Annotations (GO)",
        "Domain Architecture",
        "Subcellular Localization",
        "AlphaFold2 3D Geometry",
        "GTEx Brain Expression",
        "AD PTM & Cleavage Motifs",
        "Sliding-Window & Metal",
    ]
    dims = [280, 40, 20, 12, 12, 10, 7, 7, 6, 6]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    y_pos = np.arange(len(groups))
    palette = ["#1d4ed8"] + ["#0d9488"] * 9
    bars = ax.barh(y_pos, dims, color=palette, alpha=0.9)
    for bar, d in zip(bars, dims):
        ax.text(d + 3, bar.get_y() + bar.get_height() / 2, f"{d}-d", va="center", fontsize=9.5, fontweight="bold", color="#1e293b")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(groups, fontsize=10, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 325)
    ax.set_xlabel("Dimensions (Total = 400-d: 280 PLM + 120 Biological)", fontsize=10.5, fontweight="bold")
    ax.set_title("AD-TRACE v4.0: 400-Dimensional Multimodal Feature Representation", fontsize=12.5, fontweight="bold", pad=12)
    ax.grid(axis="x")
    save_fig(fig, "9_v4_400d_feature_architecture.png")

    # 4. Causal ROC-AUC & Calibration Comparison (10_v4_causal_benchmark_comparison.png)
    models_cmp = ["AD-TRACE v2.0\n(ProtT5 + Seq)", "AD-TRACE v3.0\n(STRING + DNA + ProtT5)", "AD-TRACE v4.0 Curated\n(400-d Stacking)"]
    roc_vals = [0.8868, 0.9468, curated_manifest["validation_causal_61"]["roc_auc"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    c_bars = ax.bar(models_cmp, roc_vals, width=0.45, color=["#64748b", "#2563eb", "#0d9488"], alpha=0.92)
    for bar, v in zip(c_bars, roc_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", va="bottom", fontsize=11, fontweight="bold", color="#0f172a")
    ax.set_ylim(0.84, 1.01)
    ax.set_ylabel("ROC-AUC", fontsize=11, fontweight="bold")
    ax.set_title("AD-TRACE Causal Benchmark ROC-AUC: v2.0 vs. v3.0 vs. v4.0 Curated (400-d)", fontsize=12, fontweight="bold", pad=12)
    ax.grid(axis="y")
    save_fig(fig, "10_v4_causal_benchmark_comparison.png")


if __name__ == "__main__":
    main()
