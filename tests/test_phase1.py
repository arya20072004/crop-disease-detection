"""
test_phase1.py
==============
Test suite for Phase 1: CCA 1 Evaluation Foundation and Handcrafted Feature Extraction.

Verifies:
1. Deterministic PlantVillage splits (38,013 / 8,146 / 8,146, disjoint, seed=42).
2. Correct class mapping for PlantDoc (25 mapped categories, 219 images, 17 excluded).
3. Duplicate detection and label-conflict reporting (11 duplicates, 8 conflicts, 3 consistent).
4. Feature-vector dimensions (HSV: 96-d, HOG: 8,100-d, total: 8,196-d).
5. Feature extraction consistency (deterministic, identical across repeated runs).
6. Invalid-image handling (file not found, corrupted file, invalid shapes).
7. Train-only scaler fitting (no data leakage, error if transforming before fitting).
8. CNN checkpoint loading and batch inference (v1 zero-shot and v2 domain-adapted).
9. CNN class-index consistency with class_names.json.
"""

import sys
import os
import json
import tempfile
from pathlib import Path
import pytest
import numpy as np

# Ensure site-packages fallback if required
for p in [
    r"C:\Users\aryab\Coding\CV\myenv\Lib\site-packages",
    r"C:\Users\aryab\Coding\AI_Model_Registry\.venv\Lib\site-packages"
]:
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.dataset_protocol import (
    load_class_names,
    PLANTDOC_TO_PLANTVILLAGE,
    DEFAULT_MANIFEST_DIR
)
from scripts.feature_extraction import (
    FeatureConfig,
    load_and_validate_image,
    extract_hsv_histogram,
    extract_hog_descriptor,
    extract_handcrafted_features,
    FeatureScaler,
    ImageCorruptedError,
    ImageInvalidShapeError
)
from scripts.cnn_adapter import (
    CNNAdapter,
    preprocess_image,
    CHECKPOINT_V1,
    CHECKPOINT_V2
)


class TestDatasetProtocol:
    """Verifies dataset manifest integrity, splits, and duplicate tracking."""

    def test_deterministic_plantvillage_splits(self):
        """Verifies exact 70/15/15 partition and strict disjointness."""
        manifest_dir = DEFAULT_MANIFEST_DIR
        train_file = manifest_dir / "plantvillage_train.json"
        val_file = manifest_dir / "plantvillage_val.json"
        test_file = manifest_dir / "plantvillage_test.json"

        assert train_file.exists(), f"Missing {train_file}"
        assert val_file.exists(), f"Missing {val_file}"
        assert test_file.exists(), f"Missing {test_file}"

        with open(train_file, "r", encoding="utf-8") as f:
            train_data = json.load(f)
        with open(val_file, "r", encoding="utf-8") as f:
            val_data = json.load(f)
        with open(test_file, "r", encoding="utf-8") as f:
            test_data = json.load(f)

        assert train_data["num_samples"] == 38013
        assert val_data["num_samples"] == 8146
        assert test_data["num_samples"] == 8146

        train_paths = {s["relative_path"] for s in train_data["samples"]}
        val_paths = {s["relative_path"] for s in val_data["samples"]}
        test_paths = {s["relative_path"] for s in test_data["samples"]}

        assert len(train_paths) == 38013
        assert len(val_paths) == 8146
        assert len(test_paths) == 8146

        # Zero overlap check
        assert len(train_paths & val_paths) == 0, "Train and Val overlap!"
        assert len(val_paths & test_paths) == 0, "Val and Test overlap!"
        assert len(train_paths & test_paths) == 0, "Train and Test overlap!"

        # Total count
        total = len(train_paths) + len(val_paths) + len(test_paths)
        assert total == 54305

    def test_correct_class_mapping(self):
        """Verifies PlantDoc test manifest mappings and excluded categories."""
        pd_file = DEFAULT_MANIFEST_DIR / "plantdoc_test.json"
        assert pd_file.exists(), f"Missing {pd_file}"

        with open(pd_file, "r", encoding="utf-8") as f:
            pd_data = json.load(f)

        assert pd_data["total_images"] == 236
        assert pd_data["mapped_images"] == 219
        assert pd_data["unmapped_images"] == 17

        class_names = load_class_names()
        mapped_categories = set()
        unmapped_categories = set()

        for s in pd_data["samples"]:
            if s["is_mapped"]:
                mapped_categories.add(s["original_class"])
                assert s["mapped_class_index"] >= 0
                assert s["mapped_class_index"] < 38
                assert class_names[s["mapped_class_index"]] == s["mapped_plantvillage_class"]
            else:
                unmapped_categories.add(s["original_class"])
                assert s["mapped_class_index"] == -1
                assert s["mapped_plantvillage_class"] is None

        assert len(mapped_categories) == 25
        assert len(unmapped_categories) == 2
        assert unmapped_categories == {"Bell_pepper leaf", "Bell_pepper leaf spot"}

    def test_duplicate_detection(self):
        """Verifies detection of 11 duplicate pairs and 8 label conflicts."""
        dup_file = DEFAULT_MANIFEST_DIR / "plantdoc_duplicates.json"
        assert dup_file.exists(), f"Missing {dup_file}"

        with open(dup_file, "r", encoding="utf-8") as f:
            dup_data = json.load(f)

        assert dup_data["duplicate_count"] == 11
        assert dup_data["conflict_count"] == 8
        assert dup_data["consistent_count"] == 3

        # Verify known conflict pair: Potato early vs late blight
        conflicts = [d for d in dup_data["duplicates"] if d["has_label_conflict"]]
        assert len(conflicts) == 8

        # Verify known consistent pair: Blueberry leaf
        consistent = [d for d in dup_data["duplicates"] if not d["has_label_conflict"]]
        assert len(consistent) == 3
        blueberry_matches = [d for d in consistent if "Blueberry" in d["test_class"]]
        assert len(blueberry_matches) == 1


class TestFeatureExtraction:
    """Verifies handcrafted feature extraction dimensions, consistency, and scaling."""

    def test_feature_vector_dimensions(self):
        """Verifies HSV (96) + HOG (8100) = 8196 dimensions."""
        cfg = FeatureConfig(image_size=(128, 128))
        assert cfg.color_dim == 96
        assert cfg.hog_dim == 8100
        assert cfg.total_dim == 8196

        dummy = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
        color = extract_hsv_histogram(dummy, bins=32)
        assert color.shape == (96,)
        assert color.dtype == np.float32

        hog = extract_hog_descriptor(dummy, cfg)
        assert hog.shape == (8100,)
        assert hog.dtype == np.float32

        full = extract_handcrafted_features(dummy, cfg)
        assert full.shape == (8196,)
        assert full.dtype == np.float32

    def test_feature_extraction_consistency(self):
        """Verifies deterministic output across repeated calls on identical input."""
        cfg = FeatureConfig(image_size=(128, 128))
        img = np.random.randint(50, 200, (150, 150, 3), dtype=np.uint8)

        feat1 = extract_handcrafted_features(img, cfg)
        feat2 = extract_handcrafted_features(img, cfg)

        assert np.array_equal(feat1, feat2)
        assert not np.isnan(feat1).any()
        assert not np.isinf(feat1).any()

    def test_invalid_image_handling(self):
        """Verifies informative errors on missing, empty, or invalid images."""
        cfg = FeatureConfig()

        # Missing file
        with pytest.raises(FileNotFoundError):
            load_and_validate_image("non_existent_image_path_12345.jpg")

        # Zero-dimension image
        with pytest.raises(ImageInvalidShapeError):
            load_and_validate_image(np.empty((0, 0, 3), dtype=np.uint8))

        # 1D array
        with pytest.raises(ImageInvalidShapeError):
            load_and_validate_image(np.array([1, 2, 3], dtype=np.uint8))

        # Corrupted file
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
            tmp.write(b"NOT_A_VALID_JPEG_HEADER")
            tmp_path = tmp.name

        try:
            with pytest.raises(ImageCorruptedError):
                load_and_validate_image(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_train_only_scaler_fitting(self):
        """Verifies StandardScaler is fit on training data only without test leakage."""
        scaler = FeatureScaler()
        assert not scaler.is_fitted

        # Transforming before fitting must fail
        with pytest.raises(RuntimeError):
            scaler.transform(np.ones((5, 10), dtype=np.float32))

        # Fit on train data
        np.random.seed(42)
        X_train = np.random.randn(100, 10).astype(np.float32) * 2.0 + 5.0
        X_test = np.random.randn(20, 10).astype(np.float32) * 3.0 + 10.0

        X_train_scaled = scaler.fit_transform(X_train)
        assert scaler.is_fitted

        # Train mean should be near 0 and std near 1
        assert np.allclose(X_train_scaled.mean(axis=0), 0.0, atol=1e-5)
        assert np.allclose(X_train_scaled.std(axis=0), 1.0, atol=1e-5)

        # Stored mean must match train mean exactly
        stored_mean = scaler.scaler.mean_.copy()
        assert np.allclose(stored_mean, X_train.mean(axis=0), atol=1e-5)

        # Transforming test data must NOT change stored parameters
        _ = scaler.transform(X_test)
        assert np.allclose(scaler.scaler.mean_, stored_mean)


class TestCNNAdapter:
    """Verifies CNN model loading, inference, and embedding extraction."""

    def test_cnn_checkpoint_loading_and_batch_inference(self):
        """Verifies loading v1 and v2 checkpoints and running batch inference."""
        assert CHECKPOINT_V1.exists(), f"Missing checkpoint v1: {CHECKPOINT_V1}"
        assert CHECKPOINT_V2.exists(), f"Missing checkpoint v2: {CHECKPOINT_V2}"

        adapter_v1 = CNNAdapter.load_v1(device="cpu")
        adapter_v2 = CNNAdapter.load_v2(device="cpu")

        assert not adapter_v1.has_plantdoc_leakage
        assert adapter_v2.has_plantdoc_leakage
        assert "Zero-Shot" in adapter_v1.model_role
        assert "Domain-Adapted" in adapter_v2.model_role

        # Batch inference test
        batch_dummy = [
            np.random.randint(0, 256, (380, 380, 3), dtype=np.uint8),
            np.random.randint(0, 256, (380, 380, 3), dtype=np.uint8)
        ]

        res = adapter_v1.predict_batch(batch_dummy, batch_size=2)
        assert res["logits"].shape == (2, 38)
        assert res["probabilities"].shape == (2, 38)
        assert res["predicted_indices"].shape == (2,)
        assert len(res["predicted_classes"]) == 2
        assert len(res["top5"]) == 2

        # Probabilities must sum to 1.0
        assert np.allclose(res["probabilities"].sum(axis=1), 1.0, atol=1e-5)

        # Embedding extraction
        embs = adapter_v1.get_embeddings(batch_dummy, batch_size=2)
        assert embs.shape == (2, 512)
        assert embs.dtype == np.float32

    def test_cnn_class_index_consistency(self):
        """Verifies class indices match official 38 class names config."""
        adapter = CNNAdapter.load_v1(device="cpu")
        official_names = load_class_names()

        assert adapter.num_classes == 38
        assert len(official_names) == 38
        assert adapter.class_names == official_names
        assert adapter.class_names[0] == "Apple___Apple_scab"
        assert adapter.class_names[37] == "Tomato___healthy"

