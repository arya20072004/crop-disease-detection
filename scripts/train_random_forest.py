"""
train_random_forest.py
======================
CCA 1 Pattern Recognition: Random Forest Implementation and Evaluation.

Implements:
1. Four bounded Random Forest configurations:
   - RF-1: trees=200, depth=None, split=2, leaf=1, max_features='sqrt'
   - RF-2: trees=300, depth=30,   split=2, leaf=1, max_features='sqrt'
   - RF-3: trees=300, depth=50,   split=2, leaf=1, max_features='sqrt'
   - RF-4: trees=300, depth=None, split=5, leaf=2, max_features='sqrt'
2. Strict train-only fitting on 9,299 samples, evaluated on 8,146 validation samples.
3. Full validation metrics: Accuracy, Macro-Precision, Macro-Recall, Macro-F1 (primary),
   Weighted-F1, per-class metrics, confusion matrix, tree node counts, tree depth, latency, and model size.
4. Immediate persistence of every configuration to disk upon completion.
5. Selection of best model based on Macro-F1.
6. Feature importance analysis:
   - HSV (0..95) vs. HOG (96..8195) aggregate breakdown.
   - Top 20 individual feature ranking.
   - Generation of publication-quality visualization plots in reports/figures/.
"""

import sys
import os
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple, List

# Ensure site-packages fallback if required
for p in [
    r"C:\Users\aryab\Coding\AI_Model_Registry\.venv\Lib\site-packages",
    r"C:\Users\aryab\Coding\CV\myenv\Lib\site-packages"
]:
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support, confusion_matrix

from scripts.dataset_protocol import load_class_names

MANIFEST_TRAIN_SUBSET = REPO_ROOT / "data" / "manifests" / "plantvillage_train_subset.json"
MANIFEST_VAL = REPO_ROOT / "data" / "manifests" / "plantvillage_val.json"

CACHE_TRAIN = REPO_ROOT / "data" / "cache" / "pv_train_subset_feats.npz"
CACHE_VAL = REPO_ROOT / "data" / "cache" / "pv_val_feats.npz"

MODEL_OUT_DIR = REPO_ROOT / "models" / "weights"
CONFIG_OUT_DIR = REPO_ROOT / "models" / "configs"
FIGURES_OUT_DIR = REPO_ROOT / "reports" / "figures"

SEED = 42

CONFIGS = [
    {
        "id": "rf_config_1",
        "name": "RF-1",
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt"
    },
    {
        "id": "rf_config_2",
        "name": "RF-2",
        "n_estimators": 300,
        "max_depth": 30,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt"
    },
    {
        "id": "rf_config_3",
        "name": "RF-3",
        "n_estimators": 300,
        "max_depth": 50,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "max_features": "sqrt"
    },
    {
        "id": "rf_config_4",
        "name": "RF-4",
        "n_estimators": 300,
        "max_depth": None,
        "min_samples_split": 5,
        "min_samples_leaf": 2,
        "max_features": "sqrt"
    }
]


def evaluate_rf_model(
    clf: RandomForestClassifier,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_names: List[str]
) -> Dict[str, Any]:
    """Computes all validation metrics, latency, and confusion matrix."""
    t0 = time.time()
    y_pred = clf.predict(X_val)
    latency_total = time.time() - t0
    latency_per_sample_ms = (latency_total / len(y_val)) * 1000.0

    acc = float(accuracy_score(y_val, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_val, y_pred, average="macro", zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_val, y_pred, average="weighted", zero_division=0
    )

    report_dict = classification_report(
        y_val,
        y_pred,
        target_names=class_names,
        digits=4,
        output_dict=True,
        zero_division=0
    )

    cm = confusion_matrix(y_val, y_pred).tolist()

    # Tree architecture statistics
    node_counts = [int(tree.tree_.node_count) for tree in clf.estimators_]
    depths = [int(tree.tree_.max_depth) for tree in clf.estimators_]

    return {
        "accuracy": acc,
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "macro_f1": float(f1_macro),
        "weighted_f1": float(f1_weighted),
        "prediction_latency_ms": latency_per_sample_ms,
        "number_of_trees": len(clf.estimators_),
        "total_tree_nodes": int(sum(node_counts)),
        "mean_tree_nodes": float(np.mean(node_counts)),
        "max_observed_tree_depth": int(max(depths)),
        "mean_observed_tree_depth": float(np.mean(depths)),
        "classification_report": report_dict,
        "confusion_matrix": cm
    }


def analyze_feature_importances(
    clf: RandomForestClassifier,
    hsv_dim: int = 96,
    hog_dim: int = 8100
) -> Dict[str, Any]:
    """
    Extracts and partitions feature importances between HSV and HOG feature families.
    Identifies top 20 individual features and generates visual plots.
    """
    importances = clf.feature_importances_
    assert len(importances) == hsv_dim + hog_dim, f"Expected {hsv_dim+hog_dim} features, got {len(importances)}"

    hsv_importances = importances[:hsv_dim]
    hog_importances = importances[hsv_dim:]

    sum_hsv = float(np.sum(hsv_importances))
    sum_hog = float(np.sum(hog_importances))
    pct_hsv = float(sum_hsv * 100.0)
    pct_hog = float(sum_hog * 100.0)
    mean_hsv = float(np.mean(hsv_importances))
    mean_hog = float(np.mean(hog_importances))

    top20_indices = np.argsort(importances)[::-1][:20]
    top20 = []
    for rank, idx in enumerate(top20_indices, 1):
        modality = "HSV_Colour" if idx < hsv_dim else "HOG_Shape"
        local_idx = idx if idx < hsv_dim else idx - hsv_dim
        top20.append({
            "rank": rank,
            "global_index": int(idx),
            "modality": modality,
            "modality_index": int(local_idx),
            "importance": float(importances[idx])
        })

    importance_summary = {
        "hsv_sum_importance": sum_hsv,
        "hog_sum_importance": sum_hog,
        "hsv_percentage": pct_hsv,
        "hog_percentage": pct_hog,
        "hsv_mean_importance": mean_hsv,
        "hog_mean_importance": mean_hog,
        "hsv_feature_count": hsv_dim,
        "hog_feature_count": hog_dim,
        "top_20_features": top20,
        "methodology_note": (
            "Feature importances are Gini-importance (mean decrease in impurity) values. "
            "They do not establish causal relevance or directly correspond to localized visual regions."
        )
    }

    # Generate Visualization Plots
    FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Plot 1: Aggregate Family Importance
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    modalities = [f"HSV Colour\n(96 dims)", f"HOG Shape\n(8,100 dims)"]
    pcts = [pct_hsv, pct_hog]
    colors = ["#2ca02c", "#1f77b4"]

    bars1 = ax1.bar(modalities, pcts, color=colors, width=0.5, edgecolor="black")
    ax1.set_ylabel("Total Gini Importance (%)")
    ax1.set_title("Aggregate Feature Importance by Modality")
    ax1.set_ylim(0, 100)
    for bar in bars1:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, yval + 1.5, f"{yval:.2f}%", ha="center", va="bottom", fontweight="bold")

    means = [mean_hsv * 1e4, mean_hog * 1e4]
    bars2 = ax2.bar(modalities, means, color=colors, width=0.5, edgecolor="black")
    ax2.set_ylabel(r"Mean Importance per Feature ($\times 10^{-4}$)")
    ax2.set_title("Mean Feature Efficiency by Modality")
    for bar in bars2:
        yval = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.1, f"{yval:.2f}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plot1_path = FIGURES_OUT_DIR / "rf_feature_importance_hsv_vs_hog.png"
    plt.savefig(plot1_path, dpi=300)
    plt.close()
    print(f"Saved aggregate importance plot to {plot1_path}", flush=True)

    # Plot 2: Top 20 Individual Features
    fig, ax = plt.subplots(figsize=(10, 6))
    top20_sorted = top20[::-1]  # ascending for horizontal bar chart
    labels = [f"Rank {f['rank']}: #{f['global_index']} ({f['modality']})" for f in top20_sorted]
    vals = [f["importance"] for f in top20_sorted]
    bar_colors = ["#2ca02c" if f["modality"] == "HSV_Colour" else "#1f77b4" for f in top20_sorted]

    bars = ax.barh(labels, vals, color=bar_colors, edgecolor="black", height=0.6)
    ax.set_xlabel("Gini Importance (Mean Decrease in Impurity)")
    ax.set_title("Top 20 Most Discriminative Individual Features (Random Forest)")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.0001, bar.get_y() + bar.get_height() / 2.0, f"{w:.5f}", ha="left", va="center", fontsize=8)

    # Add custom legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#2ca02c", edgecolor="black", label="HSV Colour Feature (0..95)"),
        Patch(facecolor="#1f77b4", edgecolor="black", label="HOG Shape Feature (96..8195)")
    ]
    ax.legend(handles=legend_elements, loc="lower right")

    plt.tight_layout()
    plot2_path = FIGURES_OUT_DIR / "rf_top_20_features.png"
    plt.savefig(plot2_path, dpi=300)
    plt.close()
    print(f"Saved top-20 features plot to {plot2_path}", flush=True)

    return importance_summary


def train_and_evaluate_random_forest() -> Dict[str, Any]:
    """
    Executes Phase 3 Random Forest training and evaluation:
    1. Loads and verifies dataset features from cache.
    2. Sequentially trains and evaluates all 4 bounded configurations.
    3. Persists each completed configuration immediately.
    4. Selects best model by validation Macro-F1.
    5. Performs feature importance analysis and generates visualization plots.
    """
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_OUT_DIR.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names()
    assert len(class_names) == 38, f"Expected 38 classes, got {len(class_names)}"

    print("======================================================================", flush=True)
    print("PHASE 3: RANDOM FOREST IMPLEMENTATION AND EVALUATION", flush=True)
    print("======================================================================", flush=True)

    print("\n--- Step 1: Loading and Verifying Feature Representation ---", flush=True)
    train_data = np.load(CACHE_TRAIN, allow_pickle=True)
    X_train, y_train = train_data["features"], train_data["labels"]

    val_data = np.load(CACHE_VAL, allow_pickle=True)
    X_val, y_val = val_data["features"], val_data["labels"]

    n_train, n_features = X_train.shape
    n_val, _ = X_val.shape

    print(f"  Training Features:   Shape={X_train.shape}, Dtype={X_train.dtype}, Classes={len(np.unique(y_train))}")
    print(f"  Validation Features: Shape={X_val.shape}, Dtype={X_val.dtype}, Classes={len(np.unique(y_val))}")

    assert n_train == 9299, f"Expected 9,299 training samples, got {n_train}"
    assert n_val == 8146, f"Expected 8,146 validation samples, got {n_val}"
    assert n_features == 8196, f"Expected 8,196 features, got {n_features}"
    assert (np.unique(y_train) == np.arange(38)).all(), "Training labels do not cover [0..37]"
    assert (np.unique(y_val) == np.arange(38)).all(), "Validation labels do not cover [0..37]"
    print("  Feature cache verification PASSED: exact dimensions and class coverage confirmed.")

    all_results = []

    print("\n--- Step 2: Training & Evaluating Bounded Random Forest Configurations ---", flush=True)
    for conf in CONFIGS:
        cfg_id = conf["id"]
        cfg_name = conf["name"]
        n_est = conf["n_estimators"]
        max_d = conf["max_depth"]
        s_split = conf["min_samples_split"]
        s_leaf = conf["min_samples_leaf"]
        m_feat = conf["max_features"]

        print(f"\n[{cfg_name}] (trees={n_est}, max_depth={max_d}, split={s_split}, leaf={s_leaf}, max_features='{m_feat}', n_jobs=-1)...", flush=True)

        clf = RandomForestClassifier(
            n_estimators=n_est,
            max_depth=max_d,
            min_samples_split=s_split,
            min_samples_leaf=s_leaf,
            max_features=m_feat,
            random_state=SEED,
            n_jobs=-1,
            class_weight=None
        )

        t_start = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - t_start

        # Evaluate on full validation set
        metrics = evaluate_rf_model(clf, X_val, y_val, class_names)
        metrics["config_id"] = cfg_id
        metrics["config_name"] = cfg_name
        metrics["hyperparameters"] = {
            "n_estimators": n_est,
            "max_depth": max_d,
            "min_samples_split": s_split,
            "min_samples_leaf": s_leaf,
            "max_features": m_feat,
            "random_state": SEED,
            "class_weight": None
        }
        metrics["train_time_sec"] = train_time

        # --- IMMEDIATE ARTIFACT PERSISTENCE (Step 5) ---
        model_file = MODEL_OUT_DIR / f"{cfg_id}.joblib"
        metrics_file = CONFIG_OUT_DIR / f"{cfg_id}_metrics.json"

        print(f"  Persisting model to {model_file}...", flush=True)
        joblib.dump(clf, model_file)
        model_size_mb = os.path.getsize(model_file) / (1024 * 1024)
        metrics["model_storage_size_mb"] = model_size_mb

        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        print(f"  {cfg_name} COMPLETED in {train_time:.2f}s | Val Acc: {metrics['accuracy']:.4f} | "
              f"Macro-F1: {metrics['macro_f1']:.4f} | Weighted-F1: {metrics['weighted_f1']:.4f} | "
              f"Trees: {metrics['number_of_trees']} | Total Nodes: {metrics['total_tree_nodes']:,} | "
              f"Max Depth: {metrics['max_observed_tree_depth']} | Latency: {metrics['prediction_latency_ms']:.3f}ms/img | "
              f"Size: {model_size_mb:.2f}MB", flush=True)

        metrics["estimator_obj"] = clf
        all_results.append(metrics)

    # --- Step 3: Best Model Selection ---
    print("\n--- Step 3: Selecting Best Random Forest (Primary Metric: Macro-F1) ---", flush=True)
    best_exp = max(all_results, key=lambda x: x["macro_f1"])

    print(f"\n{'='*70}")
    print(f"BEST RANDOM FOREST: {best_exp['config_name']} "
          f"(Val Macro-F1: {best_exp['macro_f1']:.4f}, Val Acc: {best_exp['accuracy']:.4f})")
    print(f"{'='*70}\n")

    best_estimator = best_exp["estimator_obj"]
    best_model_path = MODEL_OUT_DIR / "best_random_forest.joblib"
    overall_metrics_path = CONFIG_OUT_DIR / "random_forest_metrics.json"
    importance_report_path = CONFIG_OUT_DIR / "rf_feature_importance.json"

    print(f"Serializing best Random Forest to {best_model_path}...", flush=True)
    joblib.dump(best_estimator, best_model_path)
    best_model_size_mb = os.path.getsize(best_model_path) / (1024 * 1024)

    # --- Step 4: Feature Importance Analysis ---
    print("\n--- Step 4: Feature Importance Analysis on Best Model ---", flush=True)
    importance_analysis = analyze_feature_importances(best_estimator, hsv_dim=96, hog_dim=8100)
    print(f"  Aggregate HSV Colour Importance: {importance_analysis['hsv_percentage']:.2f}% (mean: {importance_analysis['hsv_mean_importance']:.6e})")
    print(f"  Aggregate HOG Shape Importance:  {importance_analysis['hog_percentage']:.2f}% (mean: {importance_analysis['hog_mean_importance']:.6e})")

    with open(importance_report_path, "w", encoding="utf-8") as f:
        json.dump(importance_analysis, f, indent=2)
    print(f"Saved machine-readable feature importance report to {importance_report_path}", flush=True)

    # --- Step 5: Save Master Summary Record ---
    master_summary = {
        "best_model_name": best_exp["config_name"],
        "best_config_id": best_exp["config_id"],
        "best_hyperparameters": best_exp["hyperparameters"],
        "selection_metric": "macro_f1",
        "training_subset_samples": n_train,
        "validation_samples": n_val,
        "feature_dim": n_features,
        "validation_accuracy": best_exp["accuracy"],
        "validation_macro_precision": best_exp["macro_precision"],
        "validation_macro_recall": best_exp["macro_recall"],
        "validation_macro_f1": best_exp["macro_f1"],
        "validation_weighted_f1": best_exp["weighted_f1"],
        "train_time_sec": best_exp["train_time_sec"],
        "prediction_latency_ms": best_exp["prediction_latency_ms"],
        "model_storage_size_mb": best_model_size_mb,
        "number_of_trees": best_exp["number_of_trees"],
        "total_tree_nodes": best_exp["total_tree_nodes"],
        "mean_tree_nodes": best_exp["mean_tree_nodes"],
        "max_observed_tree_depth": best_exp["max_observed_tree_depth"],
        "mean_observed_tree_depth": best_exp["mean_observed_tree_depth"],
        "feature_importance_breakdown": importance_analysis,
        "all_configurations": [
            {
                "config_id": r["config_id"],
                "config_name": r["config_name"],
                "hyperparameters": r["hyperparameters"],
                "validation_accuracy": r["accuracy"],
                "validation_macro_precision": r["macro_precision"],
                "validation_macro_recall": r["macro_recall"],
                "validation_macro_f1": r["macro_f1"],
                "validation_weighted_f1": r["weighted_f1"],
                "train_time_sec": r["train_time_sec"],
                "prediction_latency_ms": r["prediction_latency_ms"],
                "model_storage_size_mb": r["model_storage_size_mb"],
                "number_of_trees": r["number_of_trees"],
                "total_tree_nodes": r["total_tree_nodes"],
                "max_observed_tree_depth": r["max_observed_tree_depth"]
            }
            for r in all_results
        ],
        "classification_report": best_exp["classification_report"],
        "confusion_matrix": best_exp["confusion_matrix"]
    }

    with open(overall_metrics_path, "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2)

    print(f"\nMaster Random Forest metrics saved to {overall_metrics_path} (Model size: {best_model_size_mb:.2f} MB)", flush=True)
    return master_summary


if __name__ == "__main__":
    train_and_evaluate_random_forest()
