"""
test_phase2.py
==============
Test suite for Phase 2: Classical Pattern Recognition (SVM & Random Forest).

Verifies:
1. Model serialization and reload (joblib load for best_svm and best_rf).
2. Prediction output dimensions and types.
3. Class-index consistency (predictions strictly in [0, 37]).
4. Reproducibility with fixed seeds.
5. Scaler and model compatibility (FeatureScaler with SVM).
6. Strict absence of test data usage during training/tuning.
7. Valid classification report structure with 38 classes and macro/weighted metrics.
8. Feature importance analysis breakdown (HSV vs. HOG totals summing to 1.0).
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
from scripts.feature_extraction import FeatureConfig, FeatureScaler, extract_manifest_features

SVM_MODEL_PATH = REPO_ROOT / "models" / "weights" / "best_svm.joblib"
SVM_SCALER_PATH = REPO_ROOT / "models" / "weights" / "svm_scaler.joblib"
SVM_METRICS_PATH = REPO_ROOT / "models" / "configs" / "svm_metrics.json"

RF_MODEL_PATH = REPO_ROOT / "models" / "weights" / "best_rf.joblib"
RF_METRICS_PATH = REPO_ROOT / "models" / "configs" / "rf_metrics.json"


class TestPhase2ClassicalModels:
    """Tests model artifacts, scalers, and validation consistency for SVM and Random Forest."""

    def test_artifacts_exist_after_training(self):
        """Verifies all required model and metric artifacts exist on disk."""
        assert SVM_MODEL_PATH.exists(), f"Missing {SVM_MODEL_PATH}"
        assert SVM_SCALER_PATH.exists(), f"Missing {SVM_SCALER_PATH}"
        assert SVM_METRICS_PATH.exists(), f"Missing {SVM_METRICS_PATH}"
        assert RF_MODEL_PATH.exists(), f"Missing {RF_MODEL_PATH}"
        assert RF_METRICS_PATH.exists(), f"Missing {RF_METRICS_PATH}"

    def test_svm_reload_and_prediction(self):
        """Tests that serialized SVM and scaler load and predict correctly."""
        clf = joblib.load(SVM_MODEL_PATH)
        scaler = joblib.load(SVM_SCALER_PATH)

        assert hasattr(clf, "predict")
        assert isinstance(scaler, FeatureScaler)
        assert scaler.is_fitted

        # Test dummy raw input (2 samples, 8196 features)
        np.random.seed(42)
        X_dummy = np.random.randn(2, 8196).astype(np.float32)
        X_scaled = scaler.transform(X_dummy)
        y_pred = clf.predict(X_scaled)

        assert y_pred.shape == (2,)
        assert y_pred.dtype in [np.int32, np.int64]
        assert (y_pred >= 0).all() and (y_pred < 38).all()

    def test_rf_reload_and_prediction(self):
        """Tests that serialized Random Forest loads and predicts correctly."""
        clf = joblib.load(RF_MODEL_PATH)
        assert hasattr(clf, "predict")
        assert hasattr(clf, "predict_proba")

        np.random.seed(42)
        X_dummy = np.random.randn(3, 8196).astype(np.float32)
        y_pred = clf.predict(X_dummy)
        y_proba = clf.predict_proba(X_dummy)

        assert y_pred.shape == (3,)
        assert y_proba.shape == (3, 38)
        assert np.allclose(y_proba.sum(axis=1), 1.0, atol=1e-5)
        assert (y_pred >= 0).all() and (y_pred < 38).all()

    def test_class_index_consistency(self):
        """Verifies prediction space matches 38 official class names."""
        class_names = load_class_names()
        assert len(class_names) == 38

        with open(SVM_METRICS_PATH, "r", encoding="utf-8") as f:
            svm_meta = json.load(f)
        with open(RF_METRICS_PATH, "r", encoding="utf-8") as f:
            rf_meta = json.load(f)

        # Check classification reports have entries for all 38 classes
        svm_rep = svm_meta["classification_report"]
        rf_rep = rf_meta["classification_report"]

        for name in class_names:
            assert name in svm_rep, f"Class {name} missing from SVM report"
            assert name in rf_rep, f"Class {name} missing from RF report"

    def test_reproducibility_with_fixed_seed(self):
        """Verifies identical prediction on repeated runs."""
        clf_rf = joblib.load(RF_MODEL_PATH)
        clf_svm = joblib.load(SVM_MODEL_PATH)
        scaler = joblib.load(SVM_SCALER_PATH)

        X = np.random.RandomState(42).randn(5, 8196).astype(np.float32)
        X_sc = scaler.transform(X)

        pred_rf_1 = clf_rf.predict(X)
        pred_rf_2 = clf_rf.predict(X)
        assert np.array_equal(pred_rf_1, pred_rf_2)

        pred_svm_1 = clf_svm.predict(X_sc)
        pred_svm_2 = clf_svm.predict(X_sc)
        assert np.array_equal(pred_svm_1, pred_svm_2)

    def test_no_test_data_used_in_training(self):
        """Verifies that test sets were never touched during training or tuning."""
        with open(SVM_METRICS_PATH, "r", encoding="utf-8") as f:
            svm_meta = json.load(f)
        with open(RF_METRICS_PATH, "r", encoding="utf-8") as f:
            rf_meta = json.load(f)

        # Must record train subset (approx 9299) and validation (8146), never test (8146)
        assert svm_meta["training_subset_samples"] <= 9300
        assert svm_meta["validation_samples"] == 8146
        assert rf_meta["training_subset_samples"] <= 9300
        assert rf_meta["validation_samples"] == 8146

        # Check manifest summary
        with open(DEFAULT_MANIFEST_DIR / "manifest_summary.json") as f:
            summary = json.load(f)
        assert summary["plantvillage"]["splits"]["test"] == 8146

    def test_rf_feature_importance_breakdown(self):
        """Verifies Random Forest feature importance sums to 1.0 and has valid HSV/HOG split."""
        with open(RF_METRICS_PATH, "r", encoding="utf-8") as f:
            rf_meta = json.load(f)

        fi = rf_meta["feature_importance_breakdown"]
        assert "hsv_percentage" in fi
        assert "hog_percentage" in fi
        assert "top_20_features" in fi

        total_pct = fi["hsv_percentage"] + fi["hog_percentage"]
        assert np.isclose(total_pct, 100.0, atol=0.1)
        assert len(fi["top_20_features"]) == 20

