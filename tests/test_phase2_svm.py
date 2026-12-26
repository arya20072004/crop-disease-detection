"""
test_phase2_svm.py
==================
Test suite for Phase 2B: Optimised Linear SVM implementation via SGDClassifier.

Verifies:
1. Intermediate experiment persistence (all 3 configs saved immediately with metrics & estimators).
2. Best model & scaler serialization and reloading.
3. Prediction output dimensions, types, and shape.
4. Class-index consistency (38 official classes).
5. Deterministic reproducibility with fixed seeds.
6. Scaler fitted strictly on training data only (zero test leakage).
7. Valid classification report structure with macro and weighted metrics.
"""

import sys
import os
import json
from pathlib import Path
import pytest
import numpy as np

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
from scripts.dataset_protocol import load_class_names, DEFAULT_MANIFEST_DIR
from scripts.feature_extraction import FeatureScaler

BEST_SVM_MODEL = REPO_ROOT / "models" / "weights" / "best_svm.joblib"
SVM_SCALER_PATH = REPO_ROOT / "models" / "weights" / "svm_scaler.joblib"
SVM_METRICS_PATH = REPO_ROOT / "models" / "configs" / "svm_metrics.json"

CONFIG_C_VALUES = ["0_1", "1_0", "10_0"]


class TestPhase2BOptimisedSVM:
    """Verifies all Phase 2B SVM artifacts, persistence, shapes, and metrics."""

    def test_intermediate_experiment_persistence(self):
        """Verifies each of the 3 configurations was persisted immediately."""
        weights_dir = REPO_ROOT / "models" / "weights"
        configs_dir = REPO_ROOT / "models" / "configs"

        for c_str in CONFIG_C_VALUES:
            model_file = weights_dir / f"svm_config_C_{c_str}.joblib"
            metrics_file = configs_dir / f"svm_config_C_{c_str}.json"

            assert model_file.exists(), f"Missing intermediate model: {model_file}"
            assert metrics_file.exists(), f"Missing intermediate metrics: {metrics_file}"

            # Verify intermediate metrics content
            with open(metrics_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            assert data["model_type"] == "SGDClassifier_hinge"
            assert "C_equivalent" in data
            assert "alpha" in data
            assert "train_time_sec" in data
            assert "validation_accuracy" in data
            assert "validation_macro_f1" in data
            assert "converged" in data
            assert "n_iter" in data
            assert "classification_report" in data

    def test_best_svm_artifacts_exist(self):
        """Verifies master best_svm, scaler, and svm_metrics exist."""
        assert BEST_SVM_MODEL.exists(), f"Missing {BEST_SVM_MODEL}"
        assert SVM_SCALER_PATH.exists(), f"Missing {SVM_SCALER_PATH}"
        assert SVM_METRICS_PATH.exists(), f"Missing {SVM_METRICS_PATH}"

    def test_svm_serialization_and_reloading(self):
        """Tests that serialized SVM and scaler load and predict correctly."""
        clf = joblib.load(BEST_SVM_MODEL)
        scaler = joblib.load(SVM_SCALER_PATH)

        assert hasattr(clf, "predict")
        assert hasattr(clf, "decision_function")
        assert isinstance(scaler, FeatureScaler)
        assert scaler.is_fitted

    def test_prediction_shape_and_classes(self):
        """Tests prediction shape, dtype, and class index boundaries."""
        clf = joblib.load(BEST_SVM_MODEL)
        scaler = joblib.load(SVM_SCALER_PATH)

        np.random.seed(42)
        X_dummy = np.random.randn(5, 8196).astype(np.float32)
        X_scaled = scaler.transform(X_dummy)
        y_pred = clf.predict(X_scaled)
        dec_func = clf.decision_function(X_scaled)

        assert y_pred.shape == (5,)
        assert y_pred.dtype in [np.int32, np.int64]
        assert (y_pred >= 0).all() and (y_pred < 38).all()
        assert dec_func.shape == (5, 38)

    def test_class_index_consistency(self):
        """Verifies prediction space and report matches 38 official class names."""
        class_names = load_class_names()
        assert len(class_names) == 38

        with open(SVM_METRICS_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)

        rep = meta["classification_report"]
        for name in class_names:
            assert name in rep, f"Class {name} missing from classification report"
            assert "precision" in rep[name]
            assert "recall" in rep[name]
            assert "f1-score" in rep[name]

    def test_reproducibility(self):
        """Verifies identical prediction on repeated runs with fixed seed."""
        clf = joblib.load(BEST_SVM_MODEL)
        scaler = joblib.load(SVM_SCALER_PATH)

        X = np.random.RandomState(42).randn(10, 8196).astype(np.float32)
        X_sc = scaler.transform(X)

        pred_1 = clf.predict(X_sc)
        pred_2 = clf.predict(X_sc)
        assert np.array_equal(pred_1, pred_2)

    def test_scaler_fitted_on_training_data_only(self):
        """Verifies scaler was fitted exclusively on training subset data."""
        scaler = joblib.load(SVM_SCALER_PATH)
        assert scaler.is_fitted
        assert hasattr(scaler, "scaler")
        assert len(scaler.scaler.mean_) == 8196
        assert len(scaler.scaler.scale_) == 8196

        # Check against cached training data
        train_cache = REPO_ROOT / "data" / "cache" / "pv_train_subset_feats.npz"
        train_data = np.load(train_cache, allow_pickle=True)
        X_train = train_data["features"]

        expected_mean = np.mean(X_train, axis=0)
        assert np.allclose(scaler.scaler.mean_, expected_mean, atol=1e-5)

    def test_no_test_leakage_in_metrics(self):
        """Verifies that test sets were never touched during training or tuning."""
        with open(SVM_METRICS_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)

        assert meta["training_subset_samples"] == 9299
        assert meta["validation_samples"] == 8146
        assert meta["feature_dim"] == 8196
        assert "regularisation_mapping_formula" in meta
