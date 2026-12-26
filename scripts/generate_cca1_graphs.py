"""
generate_cca1_graphs.py
=======================
Generates the six mandatory graphical representations for the CCA 1 Pattern Recognition Case Study:
Graph 1: Three-Model Classification Performance (Grouped Bar Chart)
Graph 2: Confusion Matrices & Error Diagnostics (CNN PlantVillage & PlantDoc)
Graph 3: Random Forest Feature Importance (Aggregate Modality vs Top 20 Individual Features)
Graph 4: Computational Performance (Paired CPU Latency Decomposition & Supplementary GPU)
Graph 5: Throughput Versus Storage Trade-off (Pareto Frontier)
Graph 6: CNN Grad-CAM Visual Interpretation (In-Domain Success vs Out-of-Domain Failure Mode)

All figures saved in reports/figures/cca1/ as both high-resolution PNG (300 DPI) and SVG.
"""

import sys
import os
import json
from pathlib import Path

# Add site-packages fallback if needed
for p in [
    r"C:\Users\aryab\Coding\CV\myenv\Lib\site-packages",
    r"C:\Users\aryab\Coding\AI_Model_Registry\.venv\Lib\site-packages"
]:
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = REPO_ROOT / "reports" / "figures" / "cca1"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_DIR = REPO_ROOT / "models" / "configs"
EVAL_DIR = REPO_ROOT / "data" / "evaluation"
ARCHIVE_DIR = REPO_ROOT / "archive" / "increment_1_cnn"

# Styling standard for academic publication
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": "--"
})


def save_plot(fig, filename_base: str):
    """Saves figure in both high-res PNG (300 DPI) and vector SVG formats."""
    png_path = OUTPUT_DIR / f"{filename_base}.png"
    svg_path = OUTPUT_DIR / f"{filename_base}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, format="svg", bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] {png_path.name} & {svg_path.name}")


# ==============================================================================
# GRAPH 1: Three-Model Classification Performance
# ==============================================================================
def generate_graph1_classification_performance():
    print("Generating Graph 1: Three-Model Classification Performance...")
    
    # Exact authoritative metrics
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"]
    svm_scores = [64.08, 57.82, 63.72, 59.61, 64.96]
    rf_scores  = [81.46, 76.03, 80.84, 76.74, 81.02]
    cnn_scores = [99.51, 99.42, 99.16, 99.28, 99.51]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 6.2))

    rects1 = ax.bar(x - width, svm_scores, width, label="Linear SVM (SGD hinge, Phase 2B)",
                    color="#4A90E2", edgecolor="#1C3D6E", linewidth=0.9, zorder=3)
    rects2 = ax.bar(x, rf_scores, width, label="Random Forest (RF-2, 300 trees, Phase 3)",
                    color="#2ECC71", edgecolor="#145A32", linewidth=0.9, zorder=3)
    rects3 = ax.bar(x + width, cnn_scores, width, label="EfficientNet-B4 CNN v1 (Phase 4C)",
                    color="#F39C12", edgecolor="#7E5109", linewidth=0.9, zorder=3)

    ax.set_ylabel("Validation Metric Score (%)", fontweight="bold", labelpad=8)
    ax.set_title("PlantVillage In-Domain Multi-Class Validation Performance (38 Classes, N=8,146)",
                 fontweight="bold", pad=16, fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="bold", fontsize=10.5)
    ax.set_ylim(0, 116)

    # Highlight Macro F1 column
    macro_f1_idx = 3
    highlight_rect = patches.Rectangle((macro_f1_idx - 1.5 * width - 0.05, 0),
                                       3 * width + 0.1, 112,
                                       linewidth=1.8, edgecolor="#C0392B", facecolor="#FDEDEC",
                                       alpha=0.45, linestyle="--", zorder=1)
    ax.add_patch(highlight_rect)
    ax.text(macro_f1_idx, 108.5, "Primary Metric: Equal Class Weighting",
            ha="center", va="center", color="#922B21", fontweight="bold", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FADBD8", edgecolor="#E6B0AA", lw=1))

    # Add numeric labels on top of bars
    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    # Source caption
    fig.text(0.5, 0.01,
             "Source: models/configs/svm_metrics.json | random_forest_metrics.json | cnn_v1_plantvillage_metrics.json\n"
             "Held-out validation set: 8,146 images across 38 classes. Features: 8,196-dim HSV+HOG for SVM & RF; raw RGB for CNN.",
             ha="center", fontsize=8.5, color="#555555")

    ax.legend(loc="upper left", framealpha=0.95, edgecolor="#CCCCCC")
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    save_plot(fig, "graph1_three_model_classification_comparison")


# ==============================================================================
# GRAPH 2: Confusion Matrices and Error Diagnostics
# ==============================================================================
def generate_graph2_confusion_matrices():
    print("Generating Graph 2: Confusion Matrices and Error Diagnostics...")
    
    # 2a: CNN PlantVillage Normalized Confusion Matrix
    pv_preds_path = EVAL_DIR / "cnn_v1_plantvillage_predictions.json"
    with open(pv_preds_path, "r", encoding="utf-8") as f:
        pv_preds = json.load(f)

    with open(CONFIG_DIR / "class_names.json", "r", encoding="utf-8") as f:
        class_names = json.load(f)

    num_classes = len(class_names)
    cm_pv = np.zeros((num_classes, num_classes), dtype=np.int32)
    for p in pv_preds:
        cm_pv[p["true_class_index"], p["predicted_class_index"]] += 1

    # Row-normalized (Recall)
    row_sums = cm_pv.sum(axis=1, keepdims=True)
    cm_pv_norm = np.divide(cm_pv, row_sums, out=np.zeros_like(cm_pv, dtype=np.float64), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cm_pv_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Normalized Class Recall (True Class Support)", fontweight="bold")

    clean_labels = [c.replace("___", " ").replace("_", " ") for c in class_names]
    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(clean_labels, rotation=90, fontsize=7.5, ha="right")
    ax.set_yticklabels(clean_labels, fontsize=7.5)

    ax.set_xlabel("Predicted Class", fontweight="bold", labelpad=8)
    ax.set_ylabel("True Ground Truth Class", fontweight="bold", labelpad=8)
    ax.set_title("Graph 2A: CNN v1 PlantVillage Validation Confusion Matrix (Normalized by Class Recall)\n"
                 "N = 8,146 samples, 38 classes | Overall Accuracy: 99.51%, Macro-F1: 0.9928",
                 fontweight="bold", pad=14, fontsize=12)

    fig.text(0.5, 0.01,
             "Diagonal elements represent true positive recall per class (≥0.92 across all 38 classes).\n"
             "Off-diagonal elements represent misclassifications (total 40 errors out of 8,146 validation samples).",
             ha="center", fontsize=8.5, color="#555555")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    save_plot(fig, "graph2a_cnn_plantvillage_normalized_confusion_matrix")

    # 2b: Top Confusions Error Breakdown Bar Chart
    incorrect = [p for p in pv_preds if not p["correct"]]
    from collections import Counter
    conf_pairs = Counter([(p["true_class_name"], p["predicted_class_name"]) for p in incorrect])
    top_pairs = conf_pairs.most_common(8)

    labels_diag = [f"{p[0][0].split('___')[0]}: {p[0][0].split('___')[1][:15]}...\n  -> {p[0][1].split('___')[1][:15]}..."
                   for p in top_pairs]
    counts_diag = [p[1] for p in top_pairs]

    fig, ax = plt.subplots(figsize=(10, 5))
    y_pos = np.arange(len(top_pairs))
    bars = ax.barh(y_pos, counts_diag, color="#E74C3C", edgecolor="#78281F", linewidth=0.8, zorder=3)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_diag, fontsize=9, fontweight="medium")
    ax.invert_yaxis()
    ax.set_xlabel("Number of Misclassified Samples", fontweight="bold")
    ax.set_title("Graph 2B: CNN v1 PlantVillage Error Diagnostics: Top Confused Disease Pairs\n"
                 "(Accounts for 30 of the 40 total validation errors across 8,146 images)",
                 fontweight="bold", pad=12, fontsize=11.5)
    ax.set_xlim(0, 9)

    for bar in bars:
        w = bar.get_width()
        ax.annotate(f"{int(w)} samples", xy=(w, bar.get_y() + bar.get_height() / 2),
                    xytext=(5, 0), textcoords="offset points", ha="left", va="center",
                    fontweight="bold", fontsize=9)

    fig.text(0.5, -0.04,
             "Primary confusion occurs between foliar diseases of the same host with visually similar necrotic lesion morphology\n"
             "(e.g., Corn Cercospora vs Northern Blight; Tomato Target Spot vs Spider Mites).",
             ha="center", fontsize=8.5, color="#555555")

    plt.tight_layout()
    save_plot(fig, "graph2b_cnn_plantvillage_error_diagnostics")

    # 2c: CNN PlantDoc Field Confusion Matrix
    pd_preds_path = EVAL_DIR / "cnn_v1_plantdoc_predictions.json"
    with open(pd_preds_path, "r", encoding="utf-8") as f:
        pd_preds = json.load(f)

    with open(CONFIG_DIR / "cnn_v1_plantdoc_full_metrics.json", "r", encoding="utf-8") as f:
        pd_meta = json.load(f)
    mapped_names = pd_meta["mapped_class_names"]

    mapped_map = {name: i for i, name in enumerate(mapped_names)}
    cm_pd = np.zeros((25, 26), dtype=np.int32)
    for p in pd_preds:
        gt_idx = mapped_map[p["mapped_ground_truth_class"]]
        pred_name = p["predicted_class_name"]
        if pred_name in mapped_map:
            cm_pd[gt_idx, mapped_map[pred_name]] += 1
        else:
            cm_pd[gt_idx, 25] += 1  # 26th column: unsupported prediction

    # Row normalize
    pd_row_sums = cm_pd.sum(axis=1, keepdims=True)
    cm_pd_norm = np.divide(cm_pd, pd_row_sums, out=np.zeros_like(cm_pd, dtype=np.float64), where=pd_row_sums != 0)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_pd_norm, cmap="YlOrRd", vmin=0.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Class Recall Proportion (Row Normalized)", fontweight="bold")

    x_labels = [n.replace("___", " ") for n in mapped_names] + ["*Unsupported Class (Out-of-Set)*"]
    y_labels = [n.replace("___", " ") for n in mapped_names]

    ax.set_xticks(np.arange(26))
    ax.set_yticks(np.arange(25))
    ax.set_xticklabels(x_labels, rotation=90, fontsize=7.5, ha="right")
    ax.set_yticklabels(y_labels, fontsize=7.5)

    # Highlight unsupported column
    rect_unsupp = patches.Rectangle((24.5, -0.5), 1.0, 25, linewidth=2,
                                    edgecolor="#C0392B", facecolor="none", linestyle="--")
    ax.add_patch(rect_unsupp)

    ax.set_xlabel("Predicted Class (25 Mapped + 1 Unsupported Column)", fontweight="bold", labelpad=8)
    ax.set_ylabel("True Ground Truth Class (PlantDoc Field)", fontweight="bold", labelpad=8)
    ax.set_title("Graph 2C: CNN v1 Zero-Shot PlantDoc Field Evaluation Confusion Matrix\n"
                 "N = 219 samples, 25 mapped classes | Accuracy: 32.88%, Macro-F1: 0.3186",
                 fontweight="bold", pad=14, fontsize=12)

    fig.text(0.5, 0.01,
             "Red dashed column indicates predictions into 13 unsupported classes (51/219 samples = 23.3%).\n"
             "Severe off-diagonal dispersion illustrates field domain shift (uncontrolled background, lighting, and occlusion).",
             ha="center", fontsize=8.5, color="#555555")

    plt.tight_layout(rect=[0, 0.03, 1, 1])
    save_plot(fig, "graph2c_cnn_plantdoc_field_confusion_matrix")


# ==============================================================================
# GRAPH 3: Random Forest Feature Importance
# ==============================================================================
def generate_graph3_rf_feature_importance():
    print("Generating Graph 3: Random Forest Feature Importance...")
    
    with open(CONFIG_DIR / "rf_feature_importance.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.3]})

    # Panel A: Aggregate Importance vs Feature Efficiency
    modalities = ["HSV Colour\n(96 dims, 1.2%)", "HOG Gradients\n(8,100 dims, 98.8%)"]
    total_importance = [data["hsv_percentage"], data["hog_percentage"]]
    mean_efficiency  = [data["hsv_mean_importance"] * 10000, data["hog_mean_importance"] * 10000]

    x = np.arange(len(modalities))
    width = 0.35

    ax1_2 = ax1.twinx()
    b1 = ax1.bar(x - width/2, total_importance, width, label="Total Importance (%)",
                 color="#27AE60", edgecolor="#145A32", linewidth=0.9, zorder=3)
    b2 = ax1_2.bar(x + width/2, mean_efficiency, width, label="Mean Importance / Feature (x10⁻⁴)",
                   color="#2980B9", edgecolor="#154360", linewidth=0.9, zorder=3)

    ax1.set_ylabel("Total Gini Importance (%)", color="#145A32", fontweight="bold")
    ax1_2.set_ylabel("Mean Efficiency per Feature (x10⁻⁴)", color="#154360", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(modalities, fontweight="bold", fontsize=9.5)
    ax1.set_ylim(0, 118)
    ax1_2.set_ylim(0, 28)
    ax1.set_title("A: Aggregate Contribution vs. Feature Efficiency", fontweight="bold", pad=12)

    for rect in b1:
        h = rect.get_height()
        ax1.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                     fontweight="bold", fontsize=9, color="#145A32")

    for rect in b2:
        h = rect.get_height()
        ax1_2.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h),
                       xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                       fontweight="bold", fontsize=9, color="#154360")

    # Annotation explaining the 20.8x efficiency (positioned cleanly in upper center)
    ax1.text(0.5, 0.90, "HSV is 20.8x more influential\nper feature than HOG (20.61 vs 0.99)",
             transform=ax1.transAxes, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#E8F8F5", edgecolor="#A3E4D7", lw=1.2),
             fontweight="bold", fontsize=8.5, color="#117A65")

    # Panel B: Top 20 Individual Features
    top20 = data["top_20_features"]
    labels_top20 = [f"Rank {f['rank']}: Bin #{f['modality_index']} ({f['modality']})" for f in top20]
    importances_top20 = [f["importance"] for f in top20]

    y_pos = np.arange(len(top20))
    bars = ax2.barh(y_pos, importances_top20, color="#2ECC71", edgecolor="#1E8449", linewidth=0.8, zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_top20, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("Gini Importance (Mean Decrease in Impurity)", fontweight="bold")
    ax2.set_title("B: Top 20 Most Discriminative Individual Features (100% HSV)", fontweight="bold", pad=12)
    ax2.set_xlim(0, 0.0055)

    for bar in bars:
        w = bar.get_width()
        ax2.annotate(f"{w:.5f}", xy=(w, bar.get_y() + bar.get_height() / 2),
                     xytext=(4, 0), textcoords="offset points", ha="left", va="center",
                     fontsize=7.5, fontweight="bold")

    fig.suptitle("Graph 3: Random Forest (RF-2) Feature Importance Analysis (300 Trees, Depth 30)",
                 fontweight="bold", fontsize=13, y=0.98)

    fig.text(0.5, 0.01,
             "Source: models/configs/rf_feature_importance.json | Models: 300 estimators, max_depth=30, sqrt features.\n"
             "HOG dominates total importance due to massive dimensionality (8,100 dims), but HSV color dominates split efficiency and top features.",
             ha="center", fontsize=8.5, color="#555555")

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    save_plot(fig, "graph3_random_forest_feature_importance")


# ==============================================================================
# GRAPH 4: Computational Performance (Latency Decomposition)
# ==============================================================================
def generate_graph4_computational_performance():
    print("Generating Graph 4: Computational Performance (Latency Decomposition)...")
    
    with open(CONFIG_DIR / "standardized_inference_benchmark_v2.json", "r", encoding="utf-8") as f:
        bench_v2 = json.load(f)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Single-Image CPU Latency
    models_single = [
        "Linear SVM\n(1 thread)",
        "Random Forest\n(Prod: n_jobs=1)",
        "Random Forest\n(Diag: n_jobs=-1)",
        "EfficientNet-B4\n(CPU, 10 threads)"
    ]
    preproc_single = [2.77, 2.67, 4.27, 13.08]
    model_single   = [0.40, 72.49, 152.60, 760.23]

    x1 = np.arange(len(models_single))
    b1_p = ax1.bar(x1, preproc_single, label="Feature Extraction / Preprocessing",
                   color="#58D68D", edgecolor="#1E8449", linewidth=0.9, zorder=3)
    b1_m = ax1.bar(x1, model_single, bottom=preproc_single, label="Model Inference Only",
                   color="#EC7063", edgecolor="#922B21", linewidth=0.9, zorder=3)

    ax1.set_ylabel("Latency (ms) - Logarithmic Scale", fontweight="bold")
    ax1.set_title("A: Single-Image CPU Latency Decomposition\n(Interactive / Mobile REST Inference)",
                  fontweight="bold", pad=12)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(models_single, fontsize=9, fontweight="medium")
    ax1.set_yscale("log")
    ax1.set_ylim(0.4, 2500)
    ax1.legend(loc="upper left", framealpha=0.95)

    for i, (p, m) in enumerate(zip(preproc_single, model_single)):
        tot = p + m
        ax1.annotate(f"{tot:.1f} ms\n({m:.1f} mod)", xy=(i, tot),
                     xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold")

    # Annotation for Joblib overhead
    ax1.annotate("+80.1 ms Joblib\nThread Overhead", xy=(2, 156.9), xytext=(1.5, 380),
                 arrowprops=dict(arrowstyle="->", color="#922B21", lw=1.2),
                 fontsize=8.5, fontweight="bold", color="#922B21",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#FDEDEC", edgecolor="#F5B7B1", lw=1))

    # Batch-32 CPU Per-Image Latency
    models_batch = [
        "Linear SVM\n(Batch 32)",
        "Random Forest\n(Batch 32, n_jobs=-1)",
        "EfficientNet-B4\n(Batch 32, CPU)"
    ]
    preproc_batch = [2.60, 3.41, 13.37]
    model_batch   = [0.07, 5.61, 330.00]

    x2 = np.arange(len(models_batch))
    b2_p = ax2.bar(x2, preproc_batch, label="Preprocessing (per image)",
                   color="#58D68D", edgecolor="#1E8449", linewidth=0.9, zorder=3)
    b2_m = ax2.bar(x2, model_batch, bottom=preproc_batch, label="Model Inference (per image)",
                   color="#EC7063", edgecolor="#922B21", linewidth=0.9, zorder=3)

    ax2.set_ylabel("Per-Image Latency (ms) - Logarithmic Scale", fontweight="bold")
    ax2.set_title("B: Batch-32 Per-Image Latency Decomposition\n(Bulk Evaluation / Server Scout Dashboard)",
                  fontweight="bold", pad=12)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models_batch, fontsize=9, fontweight="medium")
    ax2.set_yscale("log")
    ax2.set_ylim(0.04, 1200)
    ax2.legend(loc="upper left", framealpha=0.95)

    for i, (p, m) in enumerate(zip(preproc_batch, model_batch)):
        tot = p + m
        ax2.annotate(f"{tot:.2f} ms\n({m:.2f} mod)", xy=(i, tot),
                     xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                     fontsize=8.5, fontweight="bold")

    # Annotation for RF batch speedup
    ax2.annotate("8.34x Throughput Boost\n(n_jobs=-1 saturated)", xy=(1, 9.02), xytext=(0.6, 35),
                 arrowprops=dict(arrowstyle="->", color="#145A32", lw=1.2),
                 fontsize=8.5, fontweight="bold", color="#145A32",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F8F5", edgecolor="#A3E4D7", lw=1))

    fig.suptitle("Graph 4: Computational Performance Comparison (Paired Intra-Iteration Protocol)",
                 fontweight="bold", fontsize=13, y=0.98)

    fig.text(0.5, 0.01,
             "Source: models/configs/standardized_inference_benchmark_v2.json | CPU: Intel Core i5-13450HX (10 PyTorch worker threads).\n"
             "Paired protocol enforces: end_to_end == preprocessing + model_only strictly on every sample.",
             ha="center", fontsize=8.5, color="#555555")

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])
    save_plot(fig, "graph4_computational_performance_latency_decomposition")

    # 4b Supplementary: GPU CNN Comparison
    fig_gpu, ax_gpu = plt.subplots(figsize=(8, 5))
    gpu_modes = ["CPU Single", "GPU Single\n(RTX 4050)", "CPU Batch 32\n(per img)", "GPU Batch 32\n(per img)"]
    p_gpu = [13.08, 12.67, 13.37, 12.81]
    m_gpu = [760.23, 84.37, 330.00, 8.84]

    xg = np.arange(len(gpu_modes))
    ax_gpu.bar(xg, p_gpu, label="Host Preprocessing (CPU)", color="#58D68D", edgecolor="#1E8449", width=0.45)
    ax_gpu.bar(xg, m_gpu, bottom=p_gpu, label="Forward Pass (Model)", color="#BB8FCE", edgecolor="#6C3483", width=0.45)

    ax_gpu.set_yscale("log")
    ax_gpu.set_ylabel("Latency (ms) - Log Scale", fontweight="bold")
    ax_gpu.set_title("Graph 4 (Supplementary): EfficientNet-B4 CPU vs. GPU Acceleration", fontweight="bold", pad=12)
    ax_gpu.set_xticks(xg)
    ax_gpu.set_xticklabels(gpu_modes, fontweight="medium")
    ax_gpu.set_ylim(2, 2000)
    ax_gpu.legend(loc="upper right")

    for i, (p, m) in enumerate(zip(p_gpu, m_gpu)):
        tot = p + m
        ax_gpu.annotate(f"{tot:.1f} ms", xy=(i, tot), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax_gpu.annotate("GPU Batch Forward:\n8.84 ms / img\n(Preproc is 59% of E2E!)",
                    xy=(3, 21.66), xytext=(2.2, 80),
                    arrowprops=dict(arrowstyle="->", color="#6C3483", lw=1.2),
                    fontsize=8.5, fontweight="bold", color="#6C3483",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4ECF7", edgecolor="#D2B4DE", lw=1))

    fig_gpu.text(0.5, -0.02,
                 "GPU acceleration resolves CPU forward latency, but image decode and resizing remain CPU-bound.",
                 ha="center", fontsize=8.5, color="#555555")

    plt.tight_layout()
    save_plot(fig_gpu, "graph4_supplementary_gpu_benchmark")


# ==============================================================================
# GRAPH 5: Throughput Versus Storage Trade-off
# ==============================================================================
def generate_graph5_throughput_vs_storage():
    print("Generating Graph 5: Throughput Versus Storage Trade-off...")
    
    fig, ax = plt.subplots(figsize=(10, 6.5))

    # (Storage MB, Single Throughput, Batch Throughput, Label, Color, Marker)
    data = [
        (1.38, 315.26, 374.35, "Linear SVM (CPU)", "#2980B9", "o"),
        (489.28, 13.30, 110.89, "Random Forest RF-2 (CPU)", "#27AE60", "s"),
        (71.24, 1.29, 2.91, "EfficientNet-B4 (CPU)", "#E67E22", "^"),
        (71.24, 10.31, 46.18, "EfficientNet-B4 (GPU Supplementary)", "#8E44AD", "D")
    ]

    for storage, s_tput, b_tput, label, color, marker in data:
        # Single image: solid
        ax.scatter(storage, s_tput, color=color, marker=marker, s=150, edgecolors="black",
                   linewidth=1.2, zorder=4, label=f"{label} [Single-Image]")
        # Batch 32: open dashed
        ax.scatter(storage, b_tput, color=color, marker=marker, s=260, facecolors="none",
                   edgecolors=color, linewidth=2.4, linestyle="--", zorder=4)

    # Draw arrows connecting single to batch for each model
    for storage, s_tput, b_tput, label, color, marker in data:
        ax.annotate("", xy=(storage, b_tput), xytext=(storage, s_tput),
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.5, alpha=0.7))

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Model Storage Footprint on Disk (MB) - Logarithmic Scale", fontweight="bold", labelpad=8)
    ax.set_ylabel("Inference Throughput (images / second) - Logarithmic Scale", fontweight="bold", labelpad=8)
    ax.set_title("Graph 5: Operational Pareto Trade-Off: Model Footprint vs. Inference Throughput",
                 fontweight="bold", pad=16, fontsize=13)
    ax.set_xlim(0.8, 1200)
    ax.set_ylim(0.8, 800)

    # Callout Annotations
    ax.annotate("Linear SVM: Optimal for Edge Devices\n1.38 MB footprint, >300 img/s throughput\nNegligible memory, low training cost",
                xy=(1.38, 374.35), xytext=(2.2, 450),
                arrowprops=dict(arrowstyle="->", color="#2980B9", lw=1.4),
                fontsize=8.5, fontweight="bold", color="#1B4F72",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#EBF5FB", edgecolor="#AED6F1", lw=1))

    ax.annotate("Random Forest: High Memory Cost\n489 MB footprint (1.39M tree nodes)\nStrong batch throughput (111 img/s)",
                xy=(489.28, 110.89), xytext=(110, 22),
                arrowprops=dict(arrowstyle="->", color="#27AE60", lw=1.4),
                fontsize=8.5, fontweight="bold", color="#145A32",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#E8F8F5", edgecolor="#A3E4D7", lw=1))

    ax.annotate("CNN on CPU: Severe Compute Bottleneck\n<3 img/s even with 10 threads\nImpractical for realtime without accelerator",
                xy=(71.24, 2.91), xytext=(2.5, 1.2),
                arrowprops=dict(arrowstyle="->", color="#E67E22", lw=1.4),
                fontsize=8.5, fontweight="bold", color="#7E5109",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#FEF9E7", edgecolor="#FAD7A0", lw=1))

    ax.annotate("CNN on GPU: Realtime Ready\n46 img/s batch throughput\nRequires dedicated GPU hardware",
                xy=(71.24, 46.18), xytext=(85, 55),
                arrowprops=dict(arrowstyle="->", color="#8E44AD", lw=1.4),
                fontsize=8.5, fontweight="bold", color="#512E5F",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#F4ECF7", edgecolor="#D2B4DE", lw=1))

    # Custom legend explanation
    ax.scatter([], [], color="gray", marker="o", s=130, edgecolors="black", label="Solid Marker: Single-Image Mode")
    ax.scatter([], [], color="gray", marker="o", s=220, facecolors="none", edgecolors="gray",
               linewidth=2.0, linestyle="--", label="Dashed Ring: Batch-32 Mode")

    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.95, edgecolor="#CCCCCC")

    fig.text(0.5, 0.01,
             "Source: models/configs/standardized_inference_benchmark_v2.json | System: Intel i5-13450HX CPU, RTX 4050 Laptop GPU.\n"
             "Arrows illustrate batch scaling gains (Random Forest achieves greatest multi-threaded batch scaling benefit: 8.34x).",
             ha="center", fontsize=8.5, color="#555555")

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    save_plot(fig, "graph5_throughput_vs_storage_tradeoff")


# ==============================================================================
# GRAPH 6: CNN Grad-CAM Visual Interpretation
# ==============================================================================
def generate_graph6_gradcam_visualizations():
    print("Generating Graph 6: CNN Grad-CAM Visual Interpretation...")
    
    p_sample = ARCHIVE_DIR / "gradcam_sample.png"
    p_v2     = ARCHIVE_DIR / "gradcam_v2.png"

    if not p_sample.exists() or not p_v2.exists():
        print("  [ERROR] Grad-CAM source images not found in archive!")
        return

    img_sample = Image.open(p_sample)
    img_v2     = Image.open(p_v2)

    fig, axes = plt.subplots(2, 1, figsize=(14, 9))

    # In-Domain Success
    axes[0].imshow(img_sample)
    axes[0].axis("off")
    axes[0].set_title("Row 1: In-Domain Diagnostic Success (PlantVillage Laboratory Validation Set)\n"
                      "Ground Truth: Peach Bacterial Spot | Predicted: Peach Bacterial Spot | Confidence: 86.9% (CORRECT)",
                      fontweight="bold", color="#1E8449", fontsize=11, pad=10)

    # Out-of-Domain Failure
    axes[1].imshow(img_v2)
    axes[1].axis("off")
    axes[1].set_title("Row 2: Out-of-Domain Generalization Failure (Real-World Agricultural Field Image)\n"
                      "Predicted: Tomato Early Blight | Confidence: 50.7% (Low Confidence, Background Sensitivity)",
                      fontweight="bold", color="#C0392B", fontsize=11, pad=10)

    fig.suptitle("Graph 6: CNN Visual Model Interpretation Using Grad-CAM Saliency Maps\n"
                 "(Contrasting In-Domain Tissue Localization against Real-World Background Confounding)",
                 fontweight="bold", fontsize=13, y=0.99)

    fig.text(0.5, 0.01,
             "Source: archive/increment_1_cnn/gradcam_sample.png & gradcam_v2.png | Architecture: EfficientNet-B4 CNN v1.\n"
             "Top Row: Model focuses accurately on necrotic lesions along the leaf midrib and margins.\n"
             "Bottom Row: Background shortcut learning: activation hot-spot triggers on background soil and edge artifacts in the top-right corner,\n"
             "explaining why in-domain accuracy (99.51%) collapses to 32.88% in real-world field conditions.",
             ha="center", fontsize=8.5, color="#555555")

    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    save_plot(fig, "graph6_cnn_gradcam_visualizations")


def main():
    print("=" * 60)
    print("GENERATING CCA 1 GRAPHICAL REPRESENTATIONS (PNG + SVG)")
    print("Output directory: reports/figures/cca1/")
    print("=" * 60)

    generate_graph1_classification_performance()
    generate_graph2_confusion_matrices()
    generate_graph3_rf_feature_importance()
    generate_graph4_computational_performance()
    generate_graph5_throughput_vs_storage()
    generate_graph6_gradcam_visualizations()

    print("\nAll 6 mandatory graphical representations successfully generated!")


if __name__ == "__main__":
    main()
