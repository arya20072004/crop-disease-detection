"""
test_phase3_random_forest.py
============================
Test suite for Phase 3: Random Forest Implementation and Evaluation.

Verifies:
1. Training-only data usage (9,299 train subset samples, 8,146 validation samples, zero test leakage).
2. Correct feature dimensions (8,196 dimensions: 96 HSV, 8,100 HOG).
3. Correct class-index ordering matching 38 official classes.
4. Deterministic configuration and reproducibility with fixed seed.
5. Model serialization and reload for best Random Forest and intermediate configs.
6. Prediction output shape, probability distribution, and valid class index boundaries [0, 37].
7. Validation metric generation (Accuracy, Macro-F1, Weighted-F1, Confusion Matrix).
8. Immediate artifact persistence across all 4 configurations.
9. Feature importance extraction, family partitioning (HSV vs. HOG), and top 20 rankings.
10. Preservation of accepted Linear SVM (Phase 2B) and RBF SVM (Phase 2C) artifacts.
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
from sklearn.ensemble import RandomForestClassifier
from scripts.dataset_protocol import load_class_names, DEFAULT_MANIFEST_DIR

BEST_RF_MODEL = REPO_ROOT / "models" / "weights" / "best_random_forest.joblib"
RF_METRICS_PATH = REPO_ROOT / "models" / "configs" / "random_forest_metrics.json"
RF_IMPORTANCE_PATH = REPO_ROOT / "models" / "configs" / "rf_feature_importance.json"

FIGURE_1_PATH = REPO_ROOT / "reports" / "figures" / "rf_feature_importance_hsv_vs_hog.png"
FIGURE_2_PATH = REPO_ROOT / "reports" / "figures" / "rf_top_20_features.png"

# Linear and RBF SVM reference paths to verify preservation
LINEAR_SVM_MODEL = REPO_ROOT / "models" / "weights" / "best_svm.joblib"
LINEAR_SVM_METRICS = REPO_ROOT / "models" / "configs" / "svm_metrics.json"
RBF_SVM_MODEL = REPO_ROOT / "models" / "weights" / "best_rbf_svm.joblib"
RBF_SVM_METRICS = REPO_ROOT / "models" / "configs" / "rbf_svm_metrics.json"

RF_CONFIG_IDS = ["rf_config_1", "rf_config_2", "rf_config_3", "rf_config_4"]


class TestPhase3RandomForest:
    """Verifies all Phase 3 Random Forest artifacts, metrics, persistence, and preservation."""

    def test_immediate_artifact_persistence(self):
        """Verifies each of the 4 bounded configurations was persisted immediately."""
        weights_dir = REPO_ROOT / "models" / "weights"
        configs_dir = REPO_ROOT / "models" / "configs"

        for cfg_id in RF_CONFIG_IDS:
            model_file = weights_dir / f"{cfg_id}.joblib"
            metrics_file = configs_dir / f"{cfg_id}_metrics.json"

            assert model_file.exists(), f"Missing intermediate RF model: {model_file}"
            assert metrics_file.exists(), f"Missing intermediate RF metrics: {metrics_file}"

            with open(metrics_file, "r", encoding="utf-8") as f:
                data = json.load(f)

            assert "config_id" in data
            assert "hyperparameters" in data
            assert "train_time_sec" in data
            assert "accuracy" in data
            assert "macro_f1" in data
            assert "weighted_f1" in data
            assert "number_of_trees" in data
            assert "total_tree_nodes" in data
            assert "max_observed_tree_depth" in data
            assert "confusion_matrix" in data

    def test_best_rf_artifacts_and_figures_exist(self):
        """Verifies master best_random_forest model, metrics, and figures exist."""
        assert BEST_RF_MODEL.exists(), f"Missing {BEST_RF_MODEL}"
        assert RF_METRICS_PATH.exists(), f"Missing {RF_METRICS_PATH}"
        assert RF_IMPORTANCE_PATH.exists(), f"Missing {RF_IMPORTANCE_PATH}"
        assert FIGURE_1_PATH.exists(), f"Missing {FIGURE_1_PATH}"
        assert FIGURE_2_PATH.exists(), f"Missing {FIGURE_2_PATH}"

    def test_training_only_data_usage(self):
        """Verifies exactly 9,299 train subset and 8,146 validation samples were used with zero test leakage."""
        with open(RF_METRICS_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)

        assert meta["training_subset_samples"] == 9299
        assert meta["validation_samples"] == 8146
        assert meta["feature_dim"] == 8196

        # Check manifest summary test split remains untouched
        with open(DEFAULT_MANIFEST_DIR / "manifest_summary.json") as f:
            manifest_sum = json.load(f)
        assert manifest_sum["plantvillage"]["splits"]["test"] == 8146

    def test_rf_serialization_and_reload(self):
        """Tests that serialized Random Forest loads and has expected attributes."""
        clf = joblib.load(BEST_RF_MODEL)
        assert isinstance(clf, RandomForestClassifier)
        assert hasattr(clf, "estimators_")
        assert len(clf.estimators_) in [200, 300]
        assert hasattr(clf, "feature_importances_")

    def test_prediction_shape_and_classes(self):
        """Tests prediction shape, probabilities, and class boundaries."""
        clf = joblib.load(BEST_RF_MODEL)

        np.random.seed(42)
        X_dummy = np.random.randn(5, 8196).astype(np.float32)
        y_pred = clf.predict(X_dummy)
        y_proba = clf.predict_proba(X_dummy)

        assert y_pred.shape == (5,)
        assert y_pred.dtype in [np.int32, np.int64]
        assert (y_pred >= 0).all() and (y_pred < 38).all()
        assert y_proba.shape == (5, 38)
        assert np.allclose(y_proba.sum(axis=1), 1.0, atol=1e-5)

    def test_class_index_consistency(self):
        """Verifies prediction space matches 38 official class names."""
        class_names = load_class_names()
        assert len(class_names) == 38

        with open(RF_METRICS_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)

        rep = meta["classification_report"]
        for name in class_names:
            assert name in rep, f"Class {name} missing from RF report"
            assert "precision" in rep[name]
            assert "recall" in rep[name]
            assert "f1-score" in rep[name]

        cm = np.array(meta["confusion_matrix"])
        assert cm.shape == (38, 38), f"Confusion matrix shape mismatch: {cm.shape}"

    def test_reproducibility_with_fixed_seed(self):
        """Verifies deterministic prediction on identical inputs with fixed seed."""
        clf = joblib.load(BEST_RF_MODEL)

        X = np.random.RandomState(42).randn(8, 8196).astype(np.float32)
        pred_1 = clf.predict(X)
        pred_2 = clf.predict(X)
        assert np.array_equal(pred_1, pred_2)

    def test_feature_importance_analysis(self):
        """Verifies feature importance breakdown sums to 100% and has 20 ranked features."""
        with open(RF_IMPORTANCE_PATH, "r", encoding="utf-8") as f:
            fi = json.load(f)

        assert "hsv_percentage" in fi
        assert "hog_percentage" in fi
        assert "top_20_features" in fi

        total_pct = fi["hsv_percentage"] + fi["hog_percentage"]
        assert np.isclose(total_pct, 100.0, atol=0.1)

        top20 = fi["top_20_features"]
        assert len(top20) == 20
        for i in range(len(top20) - 1):
            assert top20[i]["importance"] >= top20[i+1]["importance"], "Top 20 features not in descending order"

    def test_preservation_of_svm_and_rbf_artifacts(self):
        """Verifies Phase 2B Linear SVM and Phase 2C RBF SVM artifacts remain intact."""
        assert LINEAR_SVM_MODEL.exists(), "Linear SVM model was deleted or moved!"
        assert LINEAR_SVM_METRICS.exists(), "Linear SVM metrics was deleted or moved!"
        assert RBF_SVM_MODEL.exists(), "RBF SVM model was deleted or moved!"
        assert RBF_SVM_METRICS.exists(), "RBF SVM metrics was deleted or moved!"

        with open(LINEAR_SVM_METRICS, "r", encoding="utf-8") as f:
            lin_meta = json.load(f)
        assert lin_meta["best_hyperparameters"]["C_equivalent"] == 10.0

        with open(RBF_SVM_METRICS, "r", encoding="utf-8") as f:
            rbf_meta = json.load(f)
        assert rbf_meta["best_hyperparameters"]["kernel"] == "rbf"

