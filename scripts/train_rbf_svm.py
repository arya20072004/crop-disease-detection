"""
train_rbf_svm.py
================
CCA 1 Pattern Recognition: Approximate Nonlinear SVM using Nystroem RBF Kernel.

Pipeline:
1. Standardized 8,196-d Handcrafted Features (FeatureScaler strictly train-fitted).
2. Nystroem Kernel Approximation:
   - kernel: 'rbf'
   - n_components: 500
   - random_state: 42
   - Evaluates a spectrum of gamma values: ['scale', 1e-3, 1e-5].
3. Linear Multi-class SGDClassifier:
   - loss: 'hinge'
   - penalty: 'l2'
   - n_jobs: -1 (all 16 cores)
   - random_state: 42
4. Validation on held-out PlantVillage validation set (8,146 samples).
5. Immediate persistence of each configuration to disk without overwriting linear SVM.
"""

import sys
import os
import json
import time
import warnings
from pathlib import Path
from typing import Dict, Any, Tuple, List, Optional, Union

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
from sklearn.kernel_approximation import Nystroem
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


def evaluate_rbf_pipeline(
    scaler: FeatureScaler,
    nystroem: Nystroem,
    clf: SGDClassifier,
    X_val_raw: np.ndarray,
    y_val: np.ndarray,
    class_names: List[str]
) -> Dict[str, Any]:
    """Computes end-to-end validation metrics and latency on raw validation features."""
    t0 = time.time()
    X_val_scaled = scaler.transform(X_val_raw)
    X_val_proj = nystroem.transform(X_val_scaled)
    y_pred = clf.predict(X_val_proj)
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


def train_and_evaluate_rbf_svm(
    train_manifest: Path = MANIFEST_TRAIN_SUBSET,
    val_manifest: Path = MANIFEST_VAL,
    train_cache: Path = CACHE_TRAIN,
    val_cache: Path = CACHE_VAL,
    seed: int = SEED
) -> Dict[str, Any]:
    """
    Executes Nystroem RBF Kernel SVM parameter evaluation:
    1. Loads train subset (9,299 samples) and validation (8,146 samples) features.
    2. Fits FeatureScaler strictly on training data.
    3. Evaluates Nystroem RBF approximation over gamma values: ['scale', 1e-3, 1e-5].
    4. Persists each completed configuration immediately.
    5. Saves best nonlinear estimator as best_rbf_svm.joblib, rbf_svm_nystroem.joblib,
       rbf_svm_scaler.joblib, and rbf_svm_metrics.json.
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

    # Stage 1: FeatureScaler (Train-only fitting)
    print("\n[Stage 1] Fitting FeatureScaler strictly on training subset...", flush=True)
    t_scaler_0 = time.time()
    scaler = FeatureScaler()
    scaler.fit(X_train_raw)
    scaler_fit_time = time.time() - t_scaler_0
    X_train_scaled = scaler.transform(X_train_raw)
    print(f"  Scaler fitted in {scaler_fit_time:.2f}s", flush=True)

    # Persist the RBF scaler immediately
    scaler_path = MODEL_OUT_DIR / "rbf_svm_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    # Stage 2 & 3 Configurations to evaluate
    # Default gamma in sklearn Nystroem is None (which translates to 1 / n_features = 1/8196 ~ 1.22e-4)
    gamma_configs = [
        {"gamma_label": "scale", "gamma_val": None, "alpha": 1.0 / (n_samples * 10.0), "C_equiv": 10.0},
        {"gamma_label": "1e-3", "gamma_val": 1e-3, "alpha": 1.0 / (n_samples * 10.0), "C_equiv": 10.0},
        {"gamma_label": "1e-5", "gamma_val": 1e-5, "alpha": 1.0 / (n_samples * 10.0), "C_equiv": 10.0},
        {"gamma_label": "scale_c1", "gamma_val": None, "alpha": 1.0 / (n_samples * 1.0), "C_equiv": 1.0},
    ]

    all_results = []
    print("\n" + "=" * 70, flush=True)
    print("EVALUATING NONLINEAR SVM (Nystroem RBF Kernel + Multi-core SGDClassifier)")
    print("=" * 70, flush=True)

    for conf in gamma_configs:
        g_label = conf["gamma_label"]
        g_val = conf["gamma_val"]
        alpha = conf["alpha"]
        c_equiv = conf["C_equiv"]
        print(f"\n[Config: gamma='{g_label}', C={c_equiv}, alpha={alpha:.6e}, n_components=500]...", flush=True)

        # Stage 2: Nystroem Transformation
        t_nys_0 = time.time()
        nystroem = Nystroem(
            kernel="rbf",
            gamma=g_val,
            n_components=500,
            random_state=seed
        )
        X_train_proj = nystroem.fit_transform(X_train_scaled)
        nys_fit_time = time.time() - t_nys_0
        effective_gamma = float(nystroem.gamma) if nystroem.gamma is not None else (1.0 / n_features)

        # Stage 3: Multi-core SGDClassifier on projected features
        t_clf_0 = time.time()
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
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            clf.fit(X_train_proj, y_train)
            for w in w_list:
                if issubclass(w.category, ConvergenceWarning):
                    conv_warnings.append(str(w.message))
        clf_fit_time = time.time() - t_clf_0
        total_train_time = scaler_fit_time + nys_fit_time + clf_fit_time
        converged = len(conv_warnings) == 0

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

        # Stage 4: Validation Evaluation
        metrics = evaluate_rbf_pipeline(scaler, nystroem, clf, X_val_raw, y_val, class_names)
        metrics["gamma_label"] = g_label
        metrics["gamma_effective"] = effective_gamma
        metrics["alpha"] = alpha
        metrics["C_equivalent"] = c_equiv
        metrics["n_components"] = 500
        metrics["scaler_fit_time_sec"] = scaler_fit_time
        metrics["nystroem_fit_time_sec"] = nys_fit_time
        metrics["classifier_fit_time_sec"] = clf_fit_time
        metrics["total_train_time_sec"] = total_train_time
        metrics["converged"] = converged
        metrics["convergence_warnings"] = conv_warnings
        metrics["n_iter"] = n_iter_info

        # --- IMMEDIATE ARTIFACT PERSISTENCE (Step 4) ---
        nys_path = MODEL_OUT_DIR / f"rbf_nystroem_config_{g_label}.joblib"
        clf_path = MODEL_OUT_DIR / f"rbf_clf_config_{g_label}.joblib"
        conf_metrics_path = CONFIG_OUT_DIR / f"rbf_svm_config_{g_label}.json"

        joblib.dump(nystroem, nys_path)
        joblib.dump(clf, clf_path)
        clf_size_mb = os.path.getsize(clf_path) / (1024 * 1024)
        nys_size_mb = os.path.getsize(nys_path) / (1024 * 1024)
        total_model_size_mb = clf_size_mb + nys_size_mb
        metrics["model_storage_size_mb"] = total_model_size_mb

        config_summary = {
            "model_type": "Nystroem_RBF_SGDClassifier",
            "gamma_label": g_label,
            "gamma_effective": effective_gamma,
            "n_components": 500,
            "alpha": alpha,
            "C_equivalent": c_equiv,
            "converged": converged,
            "n_iter": n_iter_info,
            "timings": {
                "scaler_fit_time_sec": scaler_fit_time,
                "nystroem_fit_time_sec": nys_fit_time,
                "classifier_fit_time_sec": clf_fit_time,
                "total_train_time_sec": total_train_time
            },
            "model_storage_size_mb": total_model_size_mb,
            "validation_accuracy": metrics["accuracy"],
            "validation_macro_precision": metrics["macro_precision"],
            "validation_macro_recall": metrics["macro_recall"],
            "validation_macro_f1": metrics["macro_f1"],
            "validation_weighted_f1": metrics["weighted_f1"],
            "prediction_latency_ms": metrics["prediction_latency_ms"],
            "classification_report": metrics["classification_report"]
        }

        with open(conf_metrics_path, "w", encoding="utf-8") as f:
            json.dump(config_summary, f, indent=2)

        print(f"  Config {g_label}: Val Acc={metrics['accuracy']:.4f}, "
              f"Macro-F1={metrics['macro_f1']:.4f}, Weighted-F1={metrics['weighted_f1']:.4f}, "
              f"Train Time={total_train_time:.2f}s (Nys: {nys_fit_time:.2f}s, Clf: {clf_fit_time:.2f}s), "
              f"Latency={metrics['prediction_latency_ms']:.3f}ms/img, Size={total_model_size_mb:.2f}MB, Converged={converged}", flush=True)

        metrics["nystroem_obj"] = nystroem
        metrics["clf_obj"] = clf
        all_results.append(metrics)

    # Select best nonlinear model based on validation macro_f1
    best_exp = max(all_results, key=lambda x: x["macro_f1"])

    print("\n" + "=" * 70, flush=True)
    print(f"BEST NONLINEAR SVM: gamma='{best_exp['gamma_label']}' (gamma_eff={best_exp['gamma_effective']:.6e}, C={best_exp['C_equivalent']}) "
          f"| Val Macro-F1: {best_exp['macro_f1']:.4f} | Val Acc: {best_exp['accuracy']:.4f}", flush=True)
    print("=" * 70, flush=True)

    best_nystroem = best_exp["nystroem_obj"]
    best_clf = best_exp["clf_obj"]

    best_clf_path = MODEL_OUT_DIR / "best_rbf_svm.joblib"
    best_nys_path = MODEL_OUT_DIR / "rbf_svm_nystroem.joblib"
    overall_metrics_path = CONFIG_OUT_DIR / "rbf_svm_metrics.json"

    print(f"Serializing best RBF classifier to {best_clf_path}...", flush=True)
    joblib.dump(best_clf, best_clf_path)
    print(f"Serializing best Nystroem transformer to {best_nys_path}...", flush=True)
    joblib.dump(best_nystroem, best_nys_path)

    best_size_mb = (os.path.getsize(best_clf_path) + os.path.getsize(best_nys_path)) / (1024 * 1024)

    # Master summary record for RBF SVM
    master_summary = {
        "best_model_type": "Nystroem_RBF_SGDClassifier",
        "best_hyperparameters": {
            "kernel": "rbf",
            "n_components": 500,
            "gamma_label": best_exp["gamma_label"],
            "gamma_effective": best_exp["gamma_effective"],
            "alpha": best_exp["alpha"],
            "C_equivalent": best_exp["C_equivalent"],
            "loss": "hinge",
            "penalty": "l2",
            "max_iter": 1000,
            "tol": 1e-3,
            "n_jobs": -1,
            "random_state": seed
        },
        "training_subset_samples": n_samples,
        "validation_samples": len(y_val),
        "raw_feature_dim": n_features,
        "projected_feature_dim": 500,
        "validation_accuracy": best_exp["accuracy"],
        "validation_macro_precision": best_exp["macro_precision"],
        "validation_macro_recall": best_exp["macro_recall"],
        "validation_macro_f1": best_exp["macro_f1"],
        "validation_weighted_f1": best_exp["weighted_f1"],
        "timings": {
            "scaler_fit_time_sec": best_exp["scaler_fit_time_sec"],
            "nystroem_fit_time_sec": best_exp["nystroem_fit_time_sec"],
            "classifier_fit_time_sec": best_exp["classifier_fit_time_sec"],
            "total_train_time_sec": best_exp["total_train_time_sec"]
        },
        "prediction_latency_ms": best_exp["prediction_latency_ms"],
        "model_storage_size_mb": best_size_mb,
        "converged": best_exp["converged"],
        "n_iter": best_exp["n_iter"],
        "all_configurations": [
            {
                "gamma_label": r["gamma_label"],
                "gamma_effective": r["gamma_effective"],
                "C_equivalent": r["C_equivalent"],
                "alpha": r["alpha"],
                "validation_accuracy": r["accuracy"],
                "validation_macro_f1": r["macro_f1"],
                "validation_weighted_f1": r["weighted_f1"],
                "total_train_time_sec": r["total_train_time_sec"],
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

    print(f"Master RBF SVM metrics saved to {overall_metrics_path} (Model size: {best_size_mb:.2f} MB)", flush=True)
    return master_summary


if __name__ == "__main__":
    train_and_evaluate_rbf_svm()

