"""
train_svm.py
============
CCA 1 Pattern Recognition: Linear SVM Pipeline using SGDClassifier.

Replaces the single-threaded primal LinearSVC with an SGD-trained linear
hinge-loss classifier with native multi-core parallelism across all 38 One-vs-Rest
classes.

Regularisation Mapping:
-----------------------
In standard SVM (e.g. LinearSVC / SVC), the primal objective is:
    min_w  (1/2) * ||w||^2 + C * sum_{i=1}^N max(0, 1 - y_i * w^T x_i)

In SGDClassifier(loss='hinge', penalty='l2', alpha=alpha), the objective is:
    min_w  (alpha/2) * ||w||^2 + (1/N) * sum_{i=1}^N max(0, 1 - y_i * w^T x_i)

Multiplying the SGD objective by (N / alpha) demonstrates the mathematical equivalence:
    min_w  (1/2) * ||w||^2 + (1 / (N * alpha)) * sum_{i=1}^N max(0, 1 - y_i * w^T x_i)
    => C = 1 / (N * alpha)  <=>  alpha = 1 / (N * C)

For the training subset of N samples:
    - C = 0.1   =>  alpha = 1 / (N * 0.1)  = 10 / N
    - C = 1.0   =>  alpha = 1 / (N * 1.0)  = 1 / N
    - C = 10.0  =>  alpha = 1 / (N * 10.0) = 0.1 / N
"""

import sys
import os
import json
import time
import warnings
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
from sklearn.linear_model import SGDClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support

from scripts.feature_extraction import (
    FeatureConfig,
    FeatureScaler,
    extract_manifest_features
)
from scripts.dataset_protocol import load_class_names

MANIFEST_TRAIN_SUBSET = REPO_ROOT / "data" / "manifests" / "plantvillage_train_subset.json"
MANIFEST_VAL = REPO_ROOT / "data" / "manifests" / "plantvillage_val.json"

CACHE_TRAIN = REPO_ROOT / "data" / "cache" / "pv_train_subset_feats.npz"
CACHE_VAL = REPO_ROOT / "data" / "cache" / "pv_val_feats.npz"

MODEL_OUT_DIR = REPO_ROOT / "models" / "weights"
CONFIG_OUT_DIR = REPO_ROOT / "models" / "configs"

SEED = 42


def evaluate_classifier(
    clf: Any,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    class_names: List[str]
) -> Dict[str, Any]:
    """Computes validation performance metrics and latency."""
    t0 = time.time()
    y_pred = clf.predict(X_val_scaled)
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

    return {
        "accuracy": acc,
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "macro_f1": float(f1_macro),
        "weighted_f1": float(f1_weighted),
        "prediction_latency_ms": latency_per_sample_ms,
        "classification_report": report_dict
    }


def train_and_evaluate_svm(
    train_manifest: Path = MANIFEST_TRAIN_SUBSET,
    val_manifest: Path = MANIFEST_VAL,
    train_cache: Path = CACHE_TRAIN,
    val_cache: Path = CACHE_VAL,
    seed: int = SEED
) -> Dict[str, Any]:
    """
    Executes Linear SVM parameter evaluation using SGDClassifier:
    1. Loads train subset (9,299 samples) and validation (8,146 samples) features.
    2. Fits FeatureScaler strictly on training data.
    3. Evaluates 3 regularisation configurations (C in [0.1, 1.0, 10.0]) via alpha = 1 / (N * C).
    4. Persists each completed configuration immediately to disk.
    5. Selects best model, saving best_svm.joblib, svm_scaler.joblib, and svm_metrics.json.
    """
    MODEL_OUT_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_OUT_DIR.mkdir(parents=True, exist_ok=True)

    class_names = load_class_names()
    cfg = FeatureConfig(image_size=(128, 128))

    print("Loading feature representations...", flush=True)
    train_data = extract_manifest_features(train_manifest, config=cfg, cache_path=train_cache)
    val_data = extract_manifest_features(val_manifest, config=cfg, cache_path=val_cache)

    X_train_raw, y_train = train_data["features"], train_data["labels"]
    X_val_raw, y_val = val_data["features"], val_data["labels"]

    n_samples, n_features = X_train_raw.shape
    print(f"Features loaded: X_train={X_train_raw.shape}, X_val={X_val_raw.shape}", flush=True)
    assert n_features == 8196, f"Expected 8196 features, found {n_features}"

    # Strict train-only scaler fitting
    print("Fitting FeatureScaler on training features...", flush=True)
    scaler = FeatureScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_val = scaler.transform(X_val_raw)

    # Persist the fitted scaler immediately
    scaler_path = MODEL_OUT_DIR / "svm_scaler.joblib"
    print(f"Saving training FeatureScaler to {scaler_path}...", flush=True)
    joblib.dump(scaler, scaler_path)

    # 3 Regularisation configurations corresponding to C in [0.1, 1.0, 10.0]
    c_values = [0.1, 1.0, 10.0]
    all_results = []

    print("\n" + "=" * 70, flush=True)
    print("EVALUATING OPTIMISED LINEAR SVM (SGDClassifier, hinge loss, 16 cores)")
    print("=" * 70, flush=True)

    for c_val in c_values:
        alpha = 1.0 / (n_samples * c_val)
        c_str = str(c_val).replace(".", "_")
        print(f"\n[Config C={c_val}] alpha={alpha:.6e} | max_iter=1000 | tol=1e-3 | n_jobs=-1...", flush=True)

        clf = SGDClassifier(
            loss="hinge",
            penalty="l2",
            alpha=alpha,
            max_iter=1000,
            tol=1e-3,
            n_jobs=-1,
            random_state=seed
        )

        conv_warnings = []
        t_start = time.time()
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            clf.fit(X_train, y_train)
            for w in w_list:
                if issubclass(w.category, ConvergenceWarning):
                    conv_warnings.append(str(w.message))
        train_time = time.time() - t_start

        # Iteration stats across the 38 OvR models
        n_iter_arr = clf.n_iter_
        if isinstance(n_iter_arr, np.ndarray):
            n_iter_info = {
                "min": int(np.min(n_iter_arr)),
                "max": int(np.max(n_iter_arr)),
                "mean": float(np.mean(n_iter_arr))
            }
        else:
            n_iter_info = int(n_iter_arr)

        converged = len(conv_warnings) == 0

        # Evaluate on validation set
        metrics = evaluate_classifier(clf, X_val, y_val, class_names)
        metrics["C_equivalent"] = c_val
        metrics["alpha"] = alpha
        metrics["model_type"] = "SGDClassifier_hinge"
        metrics["train_time_sec"] = train_time
        metrics["converged"] = converged
        metrics["convergence_warnings"] = conv_warnings
        metrics["n_iter"] = n_iter_info
        metrics["estimator"] = clf

        # --- IMMEDIATE PERSISTENCE (Step 4) ---
        intermediate_model_path = MODEL_OUT_DIR / f"svm_config_C_{c_str}.joblib"
        intermediate_metrics_path = CONFIG_OUT_DIR / f"svm_config_C_{c_str}.json"

        print(f"  Persisting intermediate model to {intermediate_model_path}...", flush=True)
        joblib.dump(clf, intermediate_model_path)
        model_size_mb = os.path.getsize(intermediate_model_path) / (1024 * 1024)
        metrics["model_storage_size_mb"] = model_size_mb

        config_summary = {
            "model_type": "SGDClassifier_hinge",
            "C_equivalent": c_val,
            "alpha": alpha,
            "max_iter": 1000,
            "tol": 1e-3,
            "n_jobs": -1,
            "random_state": seed,
            "converged": converged,
            "n_iter": n_iter_info,
            "train_time_sec": train_time,
            "model_storage_size_mb": model_size_mb,
            "validation_accuracy": metrics["accuracy"],
            "validation_macro_precision": metrics["macro_precision"],
            "validation_macro_recall": metrics["macro_recall"],
            "validation_macro_f1": metrics["macro_f1"],
            "validation_weighted_f1": metrics["weighted_f1"],
            "prediction_latency_ms": metrics["prediction_latency_ms"],
            "classification_report": metrics["classification_report"]
        }

        with open(intermediate_metrics_path, "w", encoding="utf-8") as f:
            json.dump(config_summary, f, indent=2)

        print(f"  Config C={c_val}: Val Acc={metrics['accuracy']:.4f}, "
              f"Macro-F1={metrics['macro_f1']:.4f}, Weighted-F1={metrics['weighted_f1']:.4f}, "
              f"Train Time={train_time:.2f}s, Latency={metrics['prediction_latency_ms']:.3f}ms/img, "
              f"Size={model_size_mb:.2f}MB, Converged={converged}", flush=True)

        all_results.append(metrics)

    # Select best model based on validation macro_f1
    best_exp = max(all_results, key=lambda x: x["macro_f1"])

    print("\n" + "=" * 70, flush=True)
    print(f"BEST LINEAR SVM: C={best_exp['C_equivalent']} (alpha={best_exp['alpha']:.6e}) "
          f"| Val Macro-F1: {best_exp['macro_f1']:.4f} | Val Acc: {best_exp['accuracy']:.4f}", flush=True)
    print("=" * 70, flush=True)

    best_estimator = best_exp["estimator"]
    best_model_path = MODEL_OUT_DIR / "best_svm.joblib"
    overall_metrics_path = CONFIG_OUT_DIR / "svm_metrics.json"

    print(f"Serializing best SVM model to {best_model_path}...", flush=True)
    joblib.dump(best_estimator, best_model_path)
    best_size_mb = os.path.getsize(best_model_path) / (1024 * 1024)

    # Master summary record
    master_summary = {
        "best_model_type": "SGDClassifier_hinge",
        "best_hyperparameters": {
            "loss": "hinge",
            "penalty": "l2",
            "C_equivalent": best_exp["C_equivalent"],
            "alpha": best_exp["alpha"],
            "max_iter": 1000,
            "tol": 1e-3,
            "n_jobs": -1,
            "random_state": seed
        },
        "regularisation_mapping_formula": "alpha = 1 / (N * C)",
        "training_subset_samples": n_samples,
        "validation_samples": len(y_val),
        "feature_dim": n_features,
        "validation_accuracy": best_exp["accuracy"],
        "validation_macro_precision": best_exp["macro_precision"],
        "validation_macro_recall": best_exp["macro_recall"],
        "validation_macro_f1": best_exp["macro_f1"],
        "validation_weighted_f1": best_exp["weighted_f1"],
        "training_time_sec": best_exp["train_time_sec"],
        "prediction_latency_ms": best_exp["prediction_latency_ms"],
        "model_storage_size_mb": best_size_mb,
        "converged": best_exp["converged"],
        "n_iter": best_exp["n_iter"],
        "all_configurations": [
            {
                "C_equivalent": r["C_equivalent"],
                "alpha": r["alpha"],
                "validation_accuracy": r["accuracy"],
                "validation_macro_f1": r["macro_f1"],
                "validation_weighted_f1": r["weighted_f1"],
                "train_time_sec": r["train_time_sec"],
                "converged": r["converged"],
                "n_iter": r["n_iter"],
                "model_storage_size_mb": r["model_storage_size_mb"]
            }
            for r in all_results
        ],
        "classification_report": best_exp["classification_report"]
    }

    with open(overall_metrics_path, "w", encoding="utf-8") as f:
        json.dump(master_summary, f, indent=2)

    print(f"Master SVM metrics saved to {overall_metrics_path} (Model size: {best_size_mb:.2f} MB)", flush=True)
    return master_summary


if __name__ == "__main__":
    train_and_evaluate_svm()
