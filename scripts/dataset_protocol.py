"""
dataset_protocol.py
===================
CCA 1 Pattern Recognition Evaluation Foundation: Dataset Contracts & Manifests.

Implements deterministic dataset partitioning and manifest generation for:
1. PlantVillage (38 classes, 54,305 images):
   - Reproduces exact two-stage stratified split (random_state=42):
     Train: 38,013 images (70%)
     Validation: 8,146 images (15%)
     Test: 8,146 images (15%)
   - Saves deterministic machine-readable manifests with image paths and class indices.

2. PlantDoc (27 classes, 2,552 images total: 2,316 train, 236 test):
   - Preserves original directory structure.
   - Applies established PLANTDOC_TO_PLANTVILLAGE class mapping.
   - Evaluates mapped test benchmark: 219 images across 25 mapped categories.
   - Records excluded categories: 2 classes (17 images).
   - Identifies all 11 exact binary duplicates between train and test using MD5 checksums.
   - Detects the 8 duplicate pairs with contradictory diagnostic labels.
   - Generates test manifest with duplicate flags and mapped labels without silent dropping.
"""

import sys
import os
import json
import hashlib
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from collections import Counter

# Ensure site-packages fallback if required
for p in [
    r"C:\Users\aryab\Coding\CV\myenv\Lib\site-packages",
    r"C:\Users\aryab\Coding\AI_Model_Registry\.venv\Lib\site-packages"
]:
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

from sklearn.model_selection import train_test_split

# Base repository paths
REPO_ROOT = Path(__file__).resolve().parent.parent
PV_COLOR_DIR = REPO_ROOT / "archive" / "increment_1_cnn" / "plantvillage dataset" / "color"
PD_DIR = REPO_ROOT / "archive" / "increment_1_cnn" / "PlantDoc-Dataset"
CONFIG_CLASS_NAMES_PATH = REPO_ROOT / "models" / "configs" / "class_names.json"
DEFAULT_MANIFEST_DIR = REPO_ROOT / "data" / "manifests"

SEED = 42

# Official mapping dictionary from increment_1_cnn.py
PLANTDOC_TO_PLANTVILLAGE: Dict[str, Optional[str]] = {
    # Apple
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",

    # Blueberry
    "Blueberry leaf": "Blueberry___healthy",

    # Cherry
    "Cherry leaf": "Cherry_(including_sour)___healthy",

    # Corn
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",

    # Grape
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",

    # Peach
    "Peach leaf": "Peach___healthy",

    # Pepper
    "Pepper leaf": "Pepper,_bell___healthy",
    "Pepper leaf spot": "Pepper,_bell___Bacterial_spot",

    # Potato
    "Potato leaf": "Potato___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",

    # Raspberry
    "Raspberry leaf": "Raspberry___healthy",

    # Soybean
    "Soyabean leaf": "Soybean___healthy",

    # Squash
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",

    # Strawberry
    "Strawberry leaf": "Strawberry___healthy",

    # Tomato
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",

    # Excluded (no direct PV equivalent in original mapping)
    "Bell_pepper leaf": None,
    "Bell_pepper leaf spot": None,
    "Tomato leaf gray spot": None,
}


def compute_md5(file_path: Path) -> str:
    """Computes MD5 hash of a file efficiently in 64KB blocks."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_class_names() -> List[str]:
    """Loads ground-truth 38 class names from models/configs/class_names.json."""
    if not CONFIG_CLASS_NAMES_PATH.exists():
        raise FileNotFoundError(f"Config class_names.json not found at {CONFIG_CLASS_NAMES_PATH}")
    with open(CONFIG_CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def build_plantvillage_splits(
    pv_root: Path = PV_COLOR_DIR,
    seed: int = SEED
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Reproduces deterministic stratified train (70%), val (15%), test (15%) split of PlantVillage.
    Returns dictionary with keys 'train', 'val', 'test'.
    """
    if not pv_root.exists():
        raise FileNotFoundError(f"PlantVillage color directory not found at {pv_root}")

    class_names = load_class_names()
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    # Scan directory deterministically: sorted class names and filenames
    dir_classes = sorted([d.name for d in pv_root.iterdir() if d.is_dir()])
    if dir_classes != class_names:
        raise ValueError("Directory class list does not strictly match class_names.json")

    samples: List[str] = []
    labels: List[int] = []

    valid_extensions = {".jpg", ".jpeg", ".png"}
    for class_name in dir_classes:
        class_idx = class_to_idx[class_name]
        class_dir = pv_root / class_name
        files = sorted([f for f in class_dir.iterdir() if f.is_file() and f.suffix.lower() in valid_extensions])
        for f in files:
            # Store path relative to repository root for cross-platform portability
            rel_path = f.relative_to(REPO_ROOT).as_posix()
            samples.append(rel_path)
            labels.append(class_idx)

    if len(samples) != 54305:
        raise ValueError(f"Expected 54,305 PlantVillage images, found {len(samples)}")

    # Stage 1: 70% train, 30% temp (stratified)
    all_indices = list(range(len(samples)))
    train_idx, temp_idx = train_test_split(
        all_indices,
        test_size=0.30,
        stratify=labels,
        random_state=seed
    )

    # Stage 2: split 30% temp equally into 15% val and 15% test (stratified)
    temp_labels = [labels[i] for i in temp_idx]
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=temp_labels,
        random_state=seed
    )

    # Verification of split counts
    if len(train_idx) != 38013 or len(val_idx) != 8146 or len(test_idx) != 8146:
        raise ValueError(
            f"Split count mismatch: Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}"
        )

    # Verify disjointness
    set_train, set_val, set_test = set(train_idx), set(val_idx), set(test_idx)
    assert len(set_train & set_val) == 0, "Train and Val splits overlap!"
    assert len(set_val & set_test) == 0, "Val and Test splits overlap!"
    assert len(set_train & set_test) == 0, "Train and Test splits overlap!"

    def build_records(indices: List[int], split_name: str) -> List[Dict[str, Any]]:
        records = []
        for i in indices:
            records.append({
                "split": split_name,
                "relative_path": samples[i],
                "filename": Path(samples[i]).name,
                "class_name": class_names[labels[i]],
                "class_index": labels[i]
            })
        return records

    return {
        "train": build_records(train_idx, "train"),
        "val": build_records(val_idx, "val"),
        "test": build_records(test_idx, "test")
    }


def analyze_plantdoc_duplicates(
    pd_root: Path = PD_DIR
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Computes MD5 hashes for PlantDoc train and test sets.
    Identifies exact duplicate pairs and label contradictions.
    """
    train_dir = pd_root / "train"
    test_dir = pd_root / "test"

    if not train_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(f"PlantDoc directories missing at {pd_root}")

    # Build train hash table: hash -> record
    train_hashes: Dict[str, Dict[str, Any]] = {}
    valid_exts = {".jpg", ".jpeg", ".png"}

    for class_dir in sorted(train_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        for f in sorted(class_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in valid_exts:
                h = compute_md5(f)
                train_hashes[h] = {
                    "train_path": f.relative_to(REPO_ROOT).as_posix(),
                    "train_filename": f.name,
                    "train_class": class_name,
                    "md5": h
                }

    # Evaluate test set against train hashes
    duplicate_records: List[Dict[str, Any]] = []
    test_hashes: Dict[str, Dict[str, Any]] = {}

    for class_dir in sorted(test_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        for f in sorted(class_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in valid_exts:
                h = compute_md5(f)
                test_record = {
                    "test_path": f.relative_to(REPO_ROOT).as_posix(),
                    "test_filename": f.name,
                    "test_class": class_name,
                    "md5": h,
                    "is_duplicate_with_train": h in train_hashes
                }
                test_hashes[f.relative_to(REPO_ROOT).as_posix()] = test_record

                if h in train_hashes:
                    tr = train_hashes[h]
                    has_conflict = (tr["train_class"] != class_name)
                    dup_info = {
                        "test_path": f.relative_to(REPO_ROOT).as_posix(),
                        "test_filename": f.name,
                        "test_class": class_name,
                        "train_path": tr["train_path"],
                        "train_filename": tr["train_filename"],
                        "train_class": tr["train_class"],
                        "md5": h,
                        "label_consistent": not has_conflict,
                        "has_label_conflict": has_conflict
                    }
                    duplicate_records.append(dup_info)

    return train_hashes, duplicate_records


def build_plantdoc_manifest(
    pd_root: Path = PD_DIR
) -> Dict[str, Any]:
    """
    Constructs the official machine-readable PlantDoc test manifest.
    Categorizes mapped vs. excluded classes and flags duplicates/contradictions.
    """
    test_dir = pd_root / "test"
    class_names = load_class_names()
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    train_hashes, duplicate_records = analyze_plantdoc_duplicates(pd_root)
    hash_to_train_match = {d["md5"]: d for d in duplicate_records}

    valid_exts = {".jpg", ".jpeg", ".png"}
    test_samples: List[Dict[str, Any]] = []

    for class_dir in sorted(test_dir.iterdir()):
        if not class_dir.is_dir():
            continue
        original_class = class_dir.name
        mapped_class = PLANTDOC_TO_PLANTVILLAGE.get(original_class, None)
        is_mapped = (mapped_class is not None) and (mapped_class in class_to_idx)
        mapped_idx = class_to_idx[mapped_class] if is_mapped else -1

        for f in sorted(class_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in valid_exts:
                h = compute_md5(f)
                is_dup = h in hash_to_train_match
                dup_info = hash_to_train_match.get(h, None)

                sample_entry = {
                    "split": "test",
                    "relative_path": f.relative_to(REPO_ROOT).as_posix(),
                    "filename": f.name,
                    "original_class": original_class,
                    "mapped_plantvillage_class": mapped_class,
                    "mapped_class_index": mapped_idx,
                    "is_mapped": is_mapped,
                    "is_duplicate_with_train": is_dup,
                    "duplicate_train_path": dup_info["train_path"] if is_dup else None,
                    "duplicate_train_class": dup_info["train_class"] if is_dup else None,
                    "has_label_conflict": dup_info["has_label_conflict"] if is_dup else False,
                    "md5": h
                }
                test_samples.append(sample_entry)

    mapped_count = sum(1 for s in test_samples if s["is_mapped"])
    unmapped_count = sum(1 for s in test_samples if not s["is_mapped"])

    return {
        "dataset": "PlantDoc",
        "split": "test",
        "total_images": len(test_samples),
        "mapped_images": mapped_count,
        "unmapped_images": unmapped_count,
        "duplicate_pairs_count": len(duplicate_records),
        "conflicting_duplicate_pairs_count": sum(1 for d in duplicate_records if d["has_label_conflict"]),
        "samples": test_samples,
        "duplicate_records": duplicate_records
    }


def build_plantvillage_subset_manifest(
    pv_train_manifest_path: Path = DEFAULT_MANIFEST_DIR / "plantvillage_train.json",
    samples_per_class: int = 250,
    seed: int = SEED
) -> Dict[str, Any]:
    """
    Builds a deterministic stratified subset of PlantVillage train set:
    Selects up to samples_per_class samples per class deterministically.
    If a class has fewer samples than samples_per_class, includes all of them.
    Total samples: 9,299 across 38 classes.
    """
    if not pv_train_manifest_path.exists():
        raise FileNotFoundError(f"Train manifest not found: {pv_train_manifest_path}")

    with open(pv_train_manifest_path, "r", encoding="utf-8") as f:
        train_data = json.load(f)

    from collections import defaultdict
    by_class = defaultdict(list)
    for s in train_data["samples"]:
        by_class[s["class_name"]].append(s)

    subset_samples = []
    for c in sorted(by_class.keys()):
        # Deterministic sorting by path
        items = sorted(by_class[c], key=lambda x: x["relative_path"])
        subset_samples.extend(items[:samples_per_class])

    return {
        "dataset": "PlantVillage",
        "condition": "controlled_lab",
        "split": "train_subset_approx_250",
        "seed": seed,
        "target_per_class": samples_per_class,
        "num_samples": len(subset_samples),
        "samples": subset_samples
    }


def generate_all_manifests(output_dir: Path = DEFAULT_MANIFEST_DIR) -> Dict[str, str]:
    """Generates and writes all manifests to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, str] = {}

    print("Generating PlantVillage splits...")
    pv_splits = build_plantvillage_splits()

    for split_name, records in pv_splits.items():
        out_file = output_dir / f"plantvillage_{split_name}.json"
        manifest_data = {
            "dataset": "PlantVillage",
            "condition": "controlled_lab",
            "split": split_name,
            "seed": SEED,
            "num_samples": len(records),
            "samples": records
        }
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(manifest_data, f, indent=2)
        results[f"plantvillage_{split_name}"] = str(out_file)
        print(f"  Saved {split_name} manifest ({len(records)} samples) -> {out_file.name}")

    # Generate stratified subset manifest for RBF SVM and classical tuning
    print("Generating PlantVillage train subset (approx 250/class)...")
    subset_manifest = build_plantvillage_subset_manifest(
        pv_train_manifest_path=output_dir / "plantvillage_train.json",
        samples_per_class=250,
        seed=SEED
    )
    out_subset = output_dir / "plantvillage_train_subset.json"
    with open(out_subset, "w", encoding="utf-8") as f:
        json.dump(subset_manifest, f, indent=2)
    results["plantvillage_train_subset"] = str(out_subset)
    print(f"  Saved train subset manifest ({subset_manifest['num_samples']} samples) -> {out_subset.name}")

    print("Generating PlantDoc test manifest & duplicate report...")
    pd_manifest = build_plantdoc_manifest()

    out_pd_manifest = output_dir / "plantdoc_test.json"
    with open(out_pd_manifest, "w", encoding="utf-8") as f:
        json.dump(pd_manifest, f, indent=2)
    results["plantdoc_test"] = str(out_pd_manifest)
    print(f"  Saved PlantDoc test manifest ({pd_manifest['total_images']} samples: {pd_manifest['mapped_images']} mapped, {pd_manifest['unmapped_images']} unmapped) -> {out_pd_manifest.name}")

    out_duplicates = output_dir / "plantdoc_duplicates.json"
    with open(out_duplicates, "w", encoding="utf-8") as f:
        json.dump({
            "duplicate_count": len(pd_manifest["duplicate_records"]),
            "conflict_count": pd_manifest["conflicting_duplicate_pairs_count"],
            "consistent_count": len(pd_manifest["duplicate_records"]) - pd_manifest["conflicting_duplicate_pairs_count"],
            "duplicates": pd_manifest["duplicate_records"]
        }, f, indent=2)
    results["plantdoc_duplicates"] = str(out_duplicates)
    print(f"  Saved duplicate report ({len(pd_manifest['duplicate_records'])} pairs, {pd_manifest['conflicting_duplicate_pairs_count']} conflicts) -> {out_duplicates.name}")

    # Summary metadata file
    summary_file = output_dir / "manifest_summary.json"
    summary_data = {
        "protocol": "CCA 1 Pattern Recognition Evaluation Contract",
        "random_seed": SEED,
        "plantvillage": {
            "total_images": 54305,
            "classes": 38,
            "splits": {
                "train": len(pv_splits["train"]),
                "train_subset": subset_manifest["num_samples"],
                "val": len(pv_splits["val"]),
                "test": len(pv_splits["test"])
            }
        },
        "plantdoc_test": {
            "total_images": pd_manifest["total_images"],
            "mapped_images": pd_manifest["mapped_images"],
            "mapped_categories": 25,
            "unmapped_images": pd_manifest["unmapped_images"],
            "unmapped_categories": 2,
            "duplicate_pairs_with_train": pd_manifest["duplicate_pairs_count"],
            "conflicting_duplicates": pd_manifest["conflicting_duplicate_pairs_count"]
        }
    }
    with open(summary_file, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    results["summary"] = str(summary_file)
    print(f"  Saved protocol summary -> {summary_file.name}")

    return results



if __name__ == "__main__":
    generate_all_manifests()

