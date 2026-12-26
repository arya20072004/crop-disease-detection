"""
generate_phase4d_figures.py
===========================
Generates publication-ready comparative visualization figures for Phase 4D:
1. PlantVillage Classification Metric Comparison across Linear SVM, RF-2, and CNN v1.
2. Latency Decomposition (Preprocessing vs Model-Only) for Single-Image and Batch CPU.
3. Computational Trade-off: Storage Footprint vs Inference Throughput (Pareto Frontier).
4. Domain Generalization Gap: CNN v1 In-Domain (PlantVillage) vs Zero-Shot Out-of-Domain (PlantDoc).

Outputs saved to reports/figures/phase4d/
"""

import sys
from pathlib import Path

for p in [
    r"C:\Users\aryab\Coding\CV\myenv\Lib\site-packages",
    r"C:\Users\aryab\Coding\AI_Model_Registry\.venv\Lib\site-packages"
]:
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = Path("reports/figures/phase4d")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Set clean scientific plotting style
plt.rcParams.update({
    "font.family": "sans-serif",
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


def plot_classification_comparison():
    """Figure 1: PlantVillage Multi-Class Classification Performance."""
    metrics = ["Accuracy", "Macro Precision", "Macro Recall", "Macro F1", "Weighted F1"]
    
    # Exact values from authoritative configs
    svm_scores = [64.08, 57.82, 63.72, 59.61, 64.96]
    rf_scores  = [81.46, 76.03, 80.84, 76.74, 81.02]
    cnn_scores = [99.51, 99.42, 99.16, 99.28, 99.51]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5.5))
    
    rects1 = ax.bar(x - width, svm_scores, width, label="Linear SVM (SGD hinge, Phase 2B)", color="#4A90E2", edgecolor="black", linewidth=0.8)
    rects2 = ax.bar(x, rf_scores, width, label="Random Forest (RF-2, 300 trees, Phase 3)", color="#50E3C2", edgecolor="black", linewidth=0.8)
    rects3 = ax.bar(x + width, cnn_scores, width, label="EfficientNet-B4 CNN v1 (Phase 4C)", color="#F5A623", edgecolor="black", linewidth=0.8)

    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("PlantVillage Validation Performance (38 Classes, N=8,146)", fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontweight="semibold")
    ax.set_ylim(0, 115)
    ax.legend(loc="upper left", framealpha=0.95)

    def autolabel(rects):
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.1f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    plt.tight_layout()
    out_path = OUTPUT_DIR / "plantvillage_classification_comparison.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_latency_decomposition():
    """Figure 2: Paired CPU Latency Decomposition (Preprocessing vs Model Inference)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    # Single-Image CPU Latency (Log Scale due to 3 orders of magnitude difference)
    models_single = [
        "Linear SVM\n(1 thread)",
        "Random Forest\n(Prod: n_jobs=1)",
        "Random Forest\n(Diag: n_jobs=-1)",
        "EfficientNet-B4\n(CPU, 10 threads)"
    ]
    preproc_single = [2.77, 2.67, 4.27, 13.08]
    model_single   = [0.40, 72.49, 152.60, 760.23]

    x1 = np.arange(len(models_single))
    b1_p = ax1.bar(x1, preproc_single, label="Preprocessing", color="#7ED321", edgecolor="black", linewidth=0.8)
    b1_m = ax1.bar(x1, model_single, bottom=preproc_single, label="Model Inference", color="#D0021B", edgecolor="black", linewidth=0.8)

    ax1.set_ylabel("Latency (ms) - Log Scale", fontweight="bold")
    ax1.set_title("Single-Image Latency Decomposition (CPU)", fontweight="bold")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(models_single, fontsize=9)
    ax1.set_yscale("log")
    ax1.set_ylim(0.5, 2000)
    ax1.legend(loc="upper left")

    # Add total ms labels on top of bars
    for i, (p, m) in enumerate(zip(preproc_single, model_single)):
        total = p + m
        ax1.text(i, total * 1.15, f"{total:.1f} ms\n({m:.1f} mod)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # Batch-32 Per-Image CPU Latency
    models_batch = [
        "Linear SVM\n(Batch 32)",
        "Random Forest\n(Batch 32, n_jobs=-1)",
        "EfficientNet-B4\n(Batch 32, CPU)"
    ]
    preproc_batch = [2.60, 3.41, 13.37]
    model_batch   = [0.07, 5.61, 330.00]

    x2 = np.arange(len(models_batch))
    b2_p = ax2.bar(x2, preproc_batch, label="Preprocessing (per img)", color="#7ED321", edgecolor="black", linewidth=0.8)
    b2_m = ax2.bar(x2, model_batch, bottom=preproc_batch, label="Model Inference (per img)", color="#D0021B", edgecolor="black", linewidth=0.8)

    ax2.set_ylabel("Per-Image Latency (ms) - Log Scale", fontweight="bold")
    ax2.set_title("Batch-32 Per-Image Latency Decomposition (CPU)", fontweight="bold")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models_batch, fontsize=9)
    ax2.set_yscale("log")
    ax2.set_ylim(0.05, 1000)
    ax2.legend(loc="upper left")

    for i, (p, m) in enumerate(zip(preproc_batch, model_batch)):
        total = p + m
        ax2.text(i, total * 1.15, f"{total:.2f} ms\n({m:.2f} mod)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "inference_latency_decomposition_cpu.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_throughput_vs_storage():
    """Figure 3: Operational Trade-offs: Storage Footprint vs CPU Throughput."""
    fig, ax = plt.subplots(figsize=(9, 6))

    # Data: (Storage MB, Batch Throughput img/s, Single Throughput img/s, Label, Color, Marker)
    data = [
        (1.38, 374.35, 315.26, "Linear SVM (CPU)", "#4A90E2", "o"),
        (489.28, 110.89, 13.30, "Random Forest RF-2 (CPU)", "#50E3C2", "s"),
        (71.24, 2.91, 1.29, "EfficientNet-B4 (CPU)", "#F5A623", "^"),
        (71.24, 46.18, 10.31, "EfficientNet-B4 (GPU Supplementary)", "#BD10E0", "D")
    ]

    for storage, b_tput, s_tput, label, color, marker in data:
        # Plot single throughput
        ax.scatter(storage, s_tput, color=color, marker=marker, s=140, edgecolors="black", linewidth=1.2,
                   label=f"{label} [Single-Img]")
        # Plot batch throughput
        ax.scatter(storage, b_tput, color=color, marker=marker, s=240, facecolors="none", edgecolors=color, linewidth=2.5,
                   linestyle="--")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Model Storage Footprint (MB) - Log Scale", fontweight="bold")
    ax.set_ylabel("Inference Throughput (images / sec) - Log Scale", fontweight="bold")
    ax.set_title("Operational Trade-offs: Model Footprint vs Inference Throughput", fontweight="bold", pad=15)

    # Annotations
    ax.annotate("SVM: Minimal Storage (1.4MB)\n& Maximum Throughput (>300 img/s)",
                xy=(1.38, 374.35), xytext=(2.5, 450),
                arrowprops=dict(arrowstyle="->", color="#4A90E2", lw=1.2),
                fontsize=8.5, fontweight="bold", color="#1c497d")

    ax.annotate("RF-2: Enormous Footprint (489MB)\nSevere Single/Batch Divergence",
                xy=(489.28, 110.89), xytext=(120, 20),
                arrowprops=dict(arrowstyle="->", color="#0ca080", lw=1.2),
                fontsize=8.5, fontweight="bold", color="#0ca080")

    ax.annotate("CNN CPU: Compute Bound\n(<3 img/s on 10 threads)",
                xy=(71.24, 2.91), xytext=(15, 0.8),
                arrowprops=dict(arrowstyle="->", color="#F5A623", lw=1.2),
                fontsize=8.5, fontweight="bold", color="#b5740b")

    ax.annotate("CNN GPU: Accelerated (46 img/s)\nLimited by CPU Preprocessing",
                xy=(71.24, 46.18), xytext=(85, 45),
                arrowprops=dict(arrowstyle="->", color="#BD10E0", lw=1.2),
                fontsize=8.5, fontweight="bold", color="#7b0b94")

    # Custom legend note
    ax.scatter([], [], color="gray", marker="o", s=140, edgecolors="black", label="Solid: Single-Image Throughput")
    ax.scatter([], [], color="gray", marker="o", s=240, facecolors="none", edgecolors="gray", linewidth=2.0, linestyle="--", label="Dashed: Batch-32 Throughput")

    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.95)
    plt.tight_layout()
    out_path = OUTPUT_DIR / "throughput_vs_storage_tradeoff.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def plot_cnn_domain_shift():
    """Figure 4: EfficientNet-B4 CNN v1 Domain Shift: In-Domain vs Zero-Shot Out-of-Domain."""
    benchmarks = [
        "PlantVillage\nValidation (In-Domain)\n[N=8,146]",
        "PlantDoc Full Mapped\n(Zero-Shot Field)\n[N=219]",
        "PlantDoc Conflict-Excl.\n(Clean Labels)\n[N=211]",
        "PlantDoc Fully Dedup.\n(Zero Leakage)\n[N=208]"
    ]

    accuracies = [99.51, 32.88, 33.18, 33.17]
    macro_f1s  = [99.28, 31.86, 31.91, 31.58]

    x = np.arange(len(benchmarks))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5.5))

    r1 = ax.bar(x - width/2, accuracies, width, label="Top-1 Accuracy (%)", color="#3498DB", edgecolor="black", linewidth=0.8)
    r2 = ax.bar(x + width/2, macro_f1s, width, label="Macro F1-Score (%)", color="#E74C3C", edgecolor="black", linewidth=0.8)

    ax.set_ylabel("Score (%)", fontweight="bold")
    ax.set_title("Domain Shift Collapse: CNN v1 In-Domain vs Zero-Shot Field Evaluation", fontweight="bold", pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(benchmarks, fontweight="semibold")
    ax.set_ylim(0, 115)
    ax.legend(loc="upper right", framealpha=0.95)

    # Highlight domain gap
    ax.annotate("66.6% Accuracy Collapse\n(Severe Background & Lighting Shift)",
                xy=(1 - width/2, 33.0), xytext=(0.5, 65),
                arrowprops=dict(arrowstyle="->", color="black", lw=1.5),
                fontsize=9.5, fontweight="bold", ha="center",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFEBEE", edgecolor="#E57373", lw=1))

    for rects in [r1, r2]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(f"{height:.2f}%",
                        xy=(rect.get_x() + rect.get_width() / 2, height),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    out_path = OUTPUT_DIR / "cnn_generalization_drop.png"
    plt.savefig(out_path)
    plt.close()
    print(f"Saved: {out_path}")


def main():
    print("Generating Phase 4D Publication-Ready Figures...")
    plot_classification_comparison()
    plot_latency_decomposition()
    plot_throughput_vs_storage()
    plot_cnn_domain_shift()
    print("All Phase 4D figures successfully generated in reports/figures/phase4d/")


if __name__ == "__main__":
    main()

