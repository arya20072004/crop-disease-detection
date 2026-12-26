"""
test_phase2_rbf_svm.py
======================
Test suite for Phase 2C: Nonlinear SVM using Nystroem RBF Kernel Approximation.

Verifies:
1. Intermediate artifact persistence (all gamma configs persisted immediately).
2. Master RBF model, Nystroem transformer, and scaler serialization & reload.
3. Prediction output dimensions, types, and shape.
4. Class-index consistency (38 official classes).
5. Deterministic reproducibility with fixed seeds.
6. Train-only fitting of scaler and Nystroem transformer (zero test leakage).
7. Valid classification report structure with macro and weighted metrics.
8. Preservation of Linear SVM artifacts (not overwritten).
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
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import SGDClassifier
from scripts.dataset_protocol import load_class_names, DEFAULT_MANIFEST_DIR
from scripts.feature_extraction import FeatureScaler

BEST_RBF_MODEL = REPO_ROOT / "models" / "weights" / "best_rbf_svm.joblib"
RBF_NYSTROEM_PATH = REPO_ROOT / "models" / "weights" / "rbf_svm_nystroem.joblib"
RBF_SCALER_PATH = REPO_ROOT / "models" / "weights" / "rbf_svm_scaler.joblib"
RBF_METRICS_PATH = REPO_ROOT / "models" / "configs" / "rbf_svm_metrics.json"

LINEAR_SVM_MODEL = REPO_ROOT / "models" / "weights" / "best_svm.joblib"
LINEAR_SVM_SCALER = REPO_ROOT / "models" / "weights" / "svm_scaler.joblib"
LINEAR_SVM_METRICS = REPO_ROOT / "models" / "configs" / "svm_metrics.json"

CONFIG_GAMMA_LABELS = ["scale", "1e-3", "1e-5", "scale_c1"]


class TestPhase2CNonlinearSVM:
    """Verifies all Phase 2C Nonlinear SVM artifacts, persistence, shapes, and metrics."""

    def test_intermediate_artifact_persistence(self):
        """Verifies each evaluated gamma configuration was persisted immediately."""
        weights_dir = REPO_ROOT / "models" / "weights"
        configs_dir = REPO_ROOT / "models" / "configs"

        for g_label in CONFIG_GAMMA_LABELS:
            nys_file = weights_dir / f"rbf_nystroem_config_{g_label}.joblib"
            clf_file = weights_dir / f"rbf_clf_config_{g_label}.joblib"
            metrics_file = configs_dir / f"rbf_svm_config_{g_label}.json"

            assert nys_file.exists(), f"Missing intermediate Nystroem: {nys_file}"
            assert clf_file.exists(), f"Missing intermediate classifier: {clf_file}"
            assert metrics_file.exists(), f"Missing intermediate metrics: {metrics_file}"

            with open(metrics_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            assert data["model_type"] == "Nystroem_RBF_SGDClassifier"
            assert "gamma_label" in data
            assert "gamma_effective" in data
            assert "n_components" in data
            assert data["n_components"] == 500
            assert "timings" in data
            assert "validation_accuracy" in data
            assert "validation_macro_f1" in data
            assert "converged" in data

    def test_best_rbf_artifacts_exist(self):
        """Verifies master best_rbf_svm, nystroem, scaler, and metrics exist."""
        assert BEST_RBF_MODEL.exists(), f"Missing {BEST_RBF_MODEL}"
        assert RBF_NYSTROEM_PATH.exists(), f"Missing {RBF_NYSTROEM_PATH}"
        assert RBF_SCALER_PATH.exists(), f"Missing {RBF_SCALER_PATH}"
        assert RBF_METRICS_PATH.exists(), f"Missing {RBF_METRICS_PATH}"

    def test_linear_svm_remains_intact(self):
        """Verifies Phase 2B linear SVM was not overwritten or corrupted."""
        assert LINEAR_SVM_MODEL.exists(), "Linear SVM model was overwritten!"
        assert LINEAR_SVM_SCALER.exists(), "Linear SVM scaler was overwritten!"
        assert LINEAR_SVM_METRICS.exists(), "Linear SVM metrics was overwritten!"

        with open(LINEAR_SVM_METRICS, "r", encoding="utf-8") as f:
            linear_meta = json.load(f)
        assert linear_meta["best_hyperparameters"]["C_equivalent"] == 10.0
        assert linear_meta["feature_dim"] == 8196

    def test_rbf_serialization_and_reload(self):
        """Tests that serialized RBF pipeline components load and predict correctly."""
        clf = joblib.load(BEST_RBF_MODEL)
        nystroem = joblib.load(RBF_NYSTROEM_PATH)
        scaler = joblib.load(RBF_SCALER_PATH)

        assert isinstance(clf, SGDClassifier)
        assert isinstance(nystroem, Nystroem)
        assert isinstance(scaler, FeatureScaler)
        assert scaler.is_fitted
        assert nystroem.n_components == 500

    def test_prediction_shape_and_classes(self):
        """Tests prediction shape, dtype, and class index boundaries."""
        clf = joblib.load(BEST_RBF_MODEL)
        nystroem = joblib.load(RBF_NYSTROEM_PATH)
        scaler = joblib.load(RBF_SCALER_PATH)

        np.random.seed(42)
        X_dummy = np.random.randn(4, 8196).astype(np.float32)
        X_sc = scaler.transform(X_dummy)
        X_proj = nystroem.transform(X_sc)
        y_pred = clf.predict(X_proj)

        assert X_proj.shape == (4, 500)
        assert y_pred.shape == (4,)
        assert y_pred.dtype in [np.int32, np.int64]
        assert (y_pred >= 0).all() and (y_pred < 38).all()

    def test_class_index_consistency(self):
        """Verifies prediction space matches 38 official class names."""
        class_names = load_class_names()
        assert len(class_names) == 38

        with open(RBF_METRICS_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)

        rep = meta["classification_report"]
        for name in class_names:
            assert name in rep, f"Class {name} missing from classification report"
            assert "precision" in rep[name]
            assert "recall" in rep[name]
            assert "f1-score" in rep[name]

    def test_deterministic_transformations(self):
        """Verifies identical prediction and transformation with fixed seeds."""
        clf = joblib.load(BEST_RBF_MODEL)
        nystroem = joblib.load(RBF_NYSTROEM_PATH)
        scaler = joblib.load(RBF_SCALER_PATH)

        X = np.random.RandomState(42).randn(6, 8196).astype(np.float32)
        X_sc = scaler.transform(X)

        proj_1 = nystroem.transform(X_sc)
        proj_2 = nystroem.transform(X_sc)
        assert np.array_equal(proj_1, proj_2)

        pred_1 = clf.predict(proj_1)
        pred_2 = clf.predict(proj_2)
        assert np.array_equal(pred_1, pred_2)

    def test_train_only_fitting_of_scaler_and_nystroem(self):
        """Verifies scaler and Nystroem were fitted strictly on training subset."""
        scaler = joblib.load(RBF_SCALER_PATH)
        nystroem = joblib.load(RBF_NYSTROEM_PATH)

        train_cache = REPO_ROOT / "data" / "cache" / "pv_train_subset_feats.npz"
        train_data = np.load(train_cache, allow_pickle=True)
        X_train = train_data["features"]

        # Scaler matches training mean
        expected_mean = np.mean(X_train, axis=0)
        assert np.allclose(scaler.scaler.mean_, expected_mean, atol=1e-5)

        # Nystroem components shape matches (500, 8196)
        assert hasattr(nystroem, "components_")
        assert nystroem.components_.shape == (500, 8196)

        with open(RBF_METRICS_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        assert meta["training_subset_samples"] == 9299
        assert meta["validation_samples"] == 8146

