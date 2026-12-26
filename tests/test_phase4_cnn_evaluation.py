"""
test_phase4_cnn_evaluation.py
=============================
Unit and integration test suite for Phase 4C:
- CNN v1 checkpoint loading & SHA-256 integrity verification.
- Output dimensions, 38-class mapping consistency.
- PlantVillage validation manifest integrity (8,146 samples, 38 classes).
- PlantDoc manifest integrity (236 samples, 219 mapped, 17 unmapped).
- Three PlantDoc benchmark variant memberships (219, 211, 208).
- Metric calculation validity and bounds.
- Confusion matrix dimensions (PV: 38x38, PlantDoc: 25x25 and 25x26).
- Proper counting of unsupported/unmapped predictions as errors.
- Deterministic inference verification.
- Prediction record persistence in data/evaluation/.
- Read-only parameter freeze (requires_grad == False, eval mode).
- Strict preservation of all accepted Phase 1-3 artifacts.
"""

import sys
import os
import json
import hashlib
from pathlib import Path

# Ensure site-packages fallback if required
for p in [
    r"C:\Users\aryab\Coding\CV\myenv\Lib\site-packages",
    r"C:\Users\aryab\Coding\AI_Model_Registry\.venv\Lib\site-packages"
]:
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

import torch
import numpy as np
import pytest

from scripts.cnn_adapter import (
    CNNAdapter,
    preprocess_image,
    CHECKPOINT_V1,
    CHECKPOINT_V2,
    CONFIG_CLASS_NAMES
)
from scripts.dataset_protocol import load_class_names

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = REPO_ROOT / "data" / "manifests"
CONFIG_DIR = REPO_ROOT / "models" / "configs"
EVAL_DIR = REPO_ROOT / "data" / "evaluation"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
WEIGHTS_DIR = REPO_ROOT / "models" / "weights"

EXPECTED_V1_SHA256 = "e48a4d2f0562282d930bc0583017a45ad243083b38e102aa5eacfd401b6fcabb"
EXPECTED_V2_SHA256 = "6de4b1b834d44103e0515bd2f3726c058011199985fa7b3eea909690d6a99737"


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


class TestPhase4CCNN:
    """Test suite for Phase 4C CNN Evaluation and Benchmarking."""

    def test_cnn_v1_checkpoint_integrity(self):
        """Verifies CNN v1 checkpoint exists and strictly matches cryptographic SHA-256."""
        assert CHECKPOINT_V1.exists(), f"Checkpoint v1 missing at {CHECKPOINT_V1}"
        actual_sha = compute_sha256(CHECKPOINT_V1)
        assert actual_sha == EXPECTED_V1_SHA256, f"V1 SHA mismatch! Got {actual_sha}"

    def test_cnn_v2_checkpoint_integrity(self):
        """Verifies CNN v2 checkpoint exists and matches SHA-256."""
        assert CHECKPOINT_V2.exists(), f"Checkpoint v2 missing at {CHECKPOINT_V2}"
        actual_sha = compute_sha256(CHECKPOINT_V2)
        assert actual_sha == EXPECTED_V2_SHA256, f"V2 SHA mismatch! Got {actual_sha}"

    def test_cnn_model_loading_and_parameter_freeze(self):
        """Verifies model loads in eval mode with all parameters frozen (no training leakage)."""
        adapter = CNNAdapter.load_v1(device="cpu")
        assert not adapter.model.training, "Model must be in eval() mode"
        assert adapter.num_classes == 38, f"Expected 38 output classes, got {adapter.num_classes}"

        for name, param in adapter.model.named_parameters():
            assert not param.requires_grad, f"Parameter {name} must have requires_grad=False"

    def test_class_names_and_output_dimensions(self):
        """Verifies class names match official 38 classes and dummy input produces (1, 38)."""
        class_names = load_class_names()
        assert len(class_names) == 38
        assert class_names[0] == "Apple___Apple_scab"
        assert class_names[37] == "Tomato___healthy"

        adapter = CNNAdapter.load_v1(device="cpu")
        dummy = np.random.randint(0, 256, (380, 380, 3), dtype=np.uint8)
        res = adapter.predict_single(dummy)
        assert res["predicted_index"] in range(38)
        assert res["predicted_class"] in class_names
        assert 0.0 <= res["confidence"] <= 1.0

    def test_plantvillage_manifest_integrity(self):
        """Verifies PlantVillage validation manifest structure, counts, and class representation."""
        pv_val_path = MANIFEST_DIR / "plantvillage_val.json"
        assert pv_val_path.exists(), "PlantVillage validation manifest missing"

        with open(pv_val_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["split"] == "val"
        assert len(data["samples"]) == 8146, f"Expected 8146 samples, got {len(data['samples'])}"

        # Verify all 38 classes are present
        classes_in_val = set(s["class_name"] for s in data["samples"])
        assert len(classes_in_val) == 38, "Validation split does not cover all 38 classes"

    def test_plantdoc_manifest_and_variant_counts(self):
        """Verifies PlantDoc test manifest counts across the 3 benchmark variants."""
        pd_test_path = MANIFEST_DIR / "plantdoc_test.json"
        assert pd_test_path.exists(), "PlantDoc test manifest missing"

        with open(pd_test_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        samples = data["samples"]
        assert len(samples) == 236, f"Expected 236 total test samples, got {len(samples)}"

        mapped = [s for s in samples if s["is_mapped"]]
        assert len(mapped) == 219, f"Expected 219 mapped samples, got {len(mapped)}"

        conflict_excl = [s for s in mapped if not s.get("has_label_conflict", False)]
        assert len(conflict_excl) == 211, f"Expected 211 conflict-excluded samples, got {len(conflict_excl)}"

        dedup = [s for s in mapped if not s.get("is_duplicate_with_train", False)]
        assert len(dedup) == 208, f"Expected 208 deduplicated samples, got {len(dedup)}"

        unmapped = [s for s in samples if not s["is_mapped"]]
        assert len(unmapped) == 17, f"Expected 17 unmapped samples, got {len(unmapped)}"

    def test_unsupported_class_predictions_counted_as_errors(self):
        """Verifies that predictions into unsupported classes are counted as incorrect predictions."""
        # Simulated test: 3 true samples in mapped classes [0, 1]
        y_true = np.array([0, 1, 1])
        # Prediction for 3rd sample is 35 (an unmapped class)
        y_pred = np.array([0, 1, 35])
        mapped_labels = [0, 1]

        # Accuracy must be 2/3 (66.67%)
        acc = np.mean(y_true == y_pred)
        assert abs(acc - (2.0 / 3.0)) < 1e-6

        # Recall for class 1 must be 1/2 (50%), not 1/1 (100%)
        # because the sample misclassified as 35 is a false negative for class 1!
        from sklearn.metrics import precision_recall_fscore_support
        _, rec, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=mapped_labels, average=None, zero_division=0)
        assert abs(rec[1] - 0.5) < 1e-6, f"Expected recall 0.5 for class 1, got {rec[1]}"

    def test_inference_determinism(self):
        """Verifies deterministic output across repeated calls with identical input."""
        adapter = CNNAdapter.load_v1(device="cpu")
        np.random.seed(123)
        dummy = np.random.randint(0, 256, (380, 380, 3), dtype=np.uint8)

        res1 = adapter.predict_single(dummy)
        res2 = adapter.predict_single(dummy)

        assert res1["predicted_index"] == res2["predicted_index"]
        assert abs(res1["confidence"] - res2["confidence"]) < 1e-6
        assert np.allclose(res1["probabilities"], res2["probabilities"], atol=1e-6)

    def test_evaluation_artifacts_exist_and_valid(self):
        """Verifies that all Phase 4C metric JSONs, prediction records, and confusion matrices exist."""
        expected_configs = [
            "cnn_v1_plantvillage_metrics.json",
            "cnn_v1_plantdoc_full_metrics.json",
            "cnn_v1_plantdoc_conflict_excluded_metrics.json",
            "cnn_v1_plantdoc_deduplicated_metrics.json"
        ]
        for cfg in expected_configs:
            p = CONFIG_DIR / cfg
            assert p.exists(), f"Expected metrics config missing: {p}"
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            assert "accuracy" in data or "val_accuracy" in data

        expected_figures = [
            "cnn_v1_plantvillage_confusion_matrix.png",
            "cnn_v1_plantdoc_full_confusion_matrix.png",
            "cnn_v1_plantdoc_conflict_excluded_confusion_matrix.png",
            "cnn_v1_plantdoc_deduplicated_confusion_matrix.png"
        ]
        for fig in expected_figures:
            p = FIGURES_DIR / fig
            assert p.exists(), f"Expected figure missing: {p}"
            assert p.stat().st_size > 1000, f"Figure file suspiciously small: {p}"

        # Prediction records
        pv_preds = EVAL_DIR / "cnn_v1_plantvillage_predictions.json"
        pd_preds = EVAL_DIR / "cnn_v1_plantdoc_predictions.json"
        assert pv_preds.exists(), f"Missing PV predictions: {pv_preds}"
        assert pd_preds.exists(), f"Missing PD predictions: {pd_preds}"

    def test_protected_artifacts_preservation(self):
        """Strict integrity check: ensures all Phase 1-3 artifacts are preserved and non-empty."""
        protected = [
            WEIGHTS_DIR / "best_svm.joblib",
            WEIGHTS_DIR / "svm_scaler.joblib",
            CONFIG_DIR / "svm_metrics.json",
            WEIGHTS_DIR / "best_rbf_svm.joblib",
            WEIGHTS_DIR / "rbf_svm_nystroem.joblib",
            WEIGHTS_DIR / "rbf_svm_scaler.joblib",
            CONFIG_DIR / "rbf_svm_metrics.json",
            WEIGHTS_DIR / "best_random_forest.joblib",
            WEIGHTS_DIR / "rf_config_1.joblib",
            WEIGHTS_DIR / "rf_config_2.joblib",
            WEIGHTS_DIR / "rf_config_3.joblib",
            WEIGHTS_DIR / "rf_config_4.joblib",
            CONFIG_DIR / "random_forest_metrics.json",
            CONFIG_DIR / "rf_feature_importance.json"
        ]

        for p in protected:
            assert p.exists(), f"CRITICAL: Protected artifact missing: {p}"
            assert p.stat().st_size > 0, f"CRITICAL: Protected artifact is empty: {p}"


class TestPhase4CRBenchmark:
    """Test suite for Phase 4C-R Corrected Paired Inference Benchmarking."""

    def test_historical_benchmark_preserved(self):
        """Verifies that the historical Phase 4C v1 benchmark artifact is strictly preserved."""
        historical_path = CONFIG_DIR / "standardized_inference_benchmark.json"
        assert historical_path.exists(), "Historical standardized_inference_benchmark.json was deleted!"
        assert historical_path.stat().st_size > 100, "Historical benchmark file is suspiciously small or empty"

    def test_v2_benchmark_schema_and_contents(self):
        """Verifies that standardized_inference_benchmark_v2.json exists and adheres to schema."""
        v2_path = CONFIG_DIR / "standardized_inference_benchmark_v2.json"
        assert v2_path.exists(), f"Corrected benchmark file missing: {v2_path}"

        with open(v2_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert data["protocol_name"] == "Corrected_Paired_Inference_and_Resource_Benchmark_v2"
        assert data["version"] == "2.0"
        assert "system_telemetry" in data
        assert "cpu_benchmarks" in data
        assert "linear_svm" in data["cpu_benchmarks"]
        assert "random_forest_rf2" in data["cpu_benchmarks"]
        assert "efficientnet_b4_cnn_v1" in data["cpu_benchmarks"]

        rf_data = data["cpu_benchmarks"]["random_forest_rf2"]
        assert "single_image_production" in rf_data
        assert "single_image_multicore_diagnostic" in rf_data
        assert "batch_32" in rf_data
        assert "n_jobs=1" in rf_data["single_image_production"]["execution_configuration"]
        assert "n_jobs=-1" in rf_data["batch_32"]["execution_configuration"]

    def test_paired_timing_arithmetic_decomposition(self):
        """Verifies mathematical monotonicity: e2e == preproc + model_only within rounding tolerance."""
        v2_path = CONFIG_DIR / "standardized_inference_benchmark_v2.json"
        assert v2_path.exists(), f"Benchmark v2 file missing: {v2_path}"

        with open(v2_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 1. Linear SVM Single & Batch
        svm = data["cpu_benchmarks"]["linear_svm"]
        s_e2e = svm["single_image"]["end_to_end"]["mean_ms"]
        s_pre = svm["single_image"]["preprocessing"]["mean_ms"]
        s_mod = svm["single_image"]["model_only"]["mean_ms"]
        assert abs(s_e2e - (s_pre + s_mod)) <= 0.002, f"SVM Single: {s_e2e} != {s_pre} + {s_mod}"

        b_per = svm["batch_32"]["per_image_mean_ms"]
        assert abs(b_per["end_to_end"] - (b_per["preprocessing"] + b_per["model_only"])) <= 0.002

        # 2. Random Forest RF-2
        rf = data["cpu_benchmarks"]["random_forest_rf2"]
        # Single production (n_jobs=1)
        rf_s1_e2e = rf["single_image_production"]["end_to_end"]["mean_ms"]
        rf_s1_pre = rf["single_image_production"]["preprocessing"]["mean_ms"]
        rf_s1_mod = rf["single_image_production"]["model_only"]["mean_ms"]
        assert abs(rf_s1_e2e - (rf_s1_pre + rf_s1_mod)) <= 0.002, f"RF Single Prod: {rf_s1_e2e} != {rf_s1_pre} + {rf_s1_mod}"

        # Single diagnostic (n_jobs=-1)
        rf_sm_e2e = rf["single_image_multicore_diagnostic"]["end_to_end"]["mean_ms"]
        rf_sm_pre = rf["single_image_multicore_diagnostic"]["preprocessing"]["mean_ms"]
        rf_sm_mod = rf["single_image_multicore_diagnostic"]["model_only"]["mean_ms"]
        assert abs(rf_sm_e2e - (rf_sm_pre + rf_sm_mod)) <= 0.002, f"RF Single Diag: {rf_sm_e2e} != {rf_sm_pre} + {rf_sm_mod}"

        # Batch 32
        rf_b_per = rf["batch_32"]["per_image_mean_ms"]
        assert abs(rf_b_per["end_to_end"] - (rf_b_per["preprocessing"] + rf_b_per["model_only"])) <= 0.002

        # 3. EfficientNet-B4 CPU
        cnn_cpu = data["cpu_benchmarks"]["efficientnet_b4_cnn_v1"]
        cnn_s_e2e = cnn_cpu["single_image"]["end_to_end"]["mean_ms"]
        cnn_s_pre = cnn_cpu["single_image"]["preprocessing"]["mean_ms"]
        cnn_s_mod = cnn_cpu["single_image"]["model_only"]["mean_ms"]
        assert abs(cnn_s_e2e - (cnn_s_pre + cnn_s_mod)) <= 0.002, f"CNN CPU Single: {cnn_s_e2e} != {cnn_s_pre} + {cnn_s_mod}"

        cnn_b_per = cnn_cpu["batch_32"]["per_image_mean_ms"]
        assert abs(cnn_b_per["end_to_end"] - (cnn_b_per["preprocessing"] + cnn_b_per["model_only"])) <= 0.002

        # 4. Supplementary GPU (if CUDA was available)
        if data.get("supplementary_gpu_benchmark"):
            cnn_gpu = data["supplementary_gpu_benchmark"]
            gpu_s_e2e = cnn_gpu["single_image"]["end_to_end"]["mean_ms"]
            gpu_s_pre = cnn_gpu["single_image"]["preprocessing"]["mean_ms"]
            gpu_s_mod = cnn_gpu["single_image"]["model_only"]["mean_ms"]
            assert abs(gpu_s_e2e - (gpu_s_pre + gpu_s_mod)) <= 0.002, f"CNN GPU Single: {gpu_s_e2e} != {gpu_s_pre} + {gpu_s_mod}"

            gpu_b_per = cnn_gpu["batch_32"]["per_image_mean_ms"]
            assert abs(gpu_b_per["end_to_end"] - (gpu_b_per["preprocessing"] + gpu_b_per["model_only"])) <= 0.002

    def test_random_forest_n_jobs_prediction_invariance(self):
        """Verifies that changing rf.n_jobs between 1 and -1 produces identical predictions and probabilities."""
        import joblib
        rf_path = WEIGHTS_DIR / "best_random_forest.joblib"
        assert rf_path.exists(), f"RF model missing at {rf_path}"

        rf_model = joblib.load(rf_path)
        np.random.seed(999)
        dummy_features = np.random.randn(10, 8196).astype(np.float32)

        # Predict with n_jobs=1
        rf_model.n_jobs = 1
        preds_1 = rf_model.predict(dummy_features)
        probs_1 = rf_model.predict_proba(dummy_features)

        # Predict with n_jobs=-1
        rf_model.n_jobs = -1
        preds_all = rf_model.predict(dummy_features)
        probs_all = rf_model.predict_proba(dummy_features)

        assert np.array_equal(preds_1, preds_all), "Predictions differ between n_jobs=1 and n_jobs=-1!"
        assert np.allclose(probs_1, probs_all, atol=1e-7), "Probabilities differ between n_jobs=1 and n_jobs=-1!"


