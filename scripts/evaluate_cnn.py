"""
evaluate_cnn.py
===============
Phase 4C: Authorized CNN v1 Evaluation on PlantVillage and PlantDoc.

Evaluates EfficientNet-B4 CNN v1 (archive/increment_1_cnn/best_model.pth) on:
1. PlantVillage Validation Set (8,146 samples, 38 classes).
2. PlantDoc Field Benchmark across 3 explicit variants:
   - Full mapped (219 samples, 25 classes)
   - Conflict-excluded (211 samples, excluding 8 contradictory-label duplicates)
   - Fully deduplicated (208 samples, excluding all 11 exact train-test duplicates)

Computes top-1 accuracy, macro/weighted precision, recall, F1, per-class metrics,
and confusion matrices. Saves metrics to models/configs/ and prediction records to
data/evaluation/.
"""

import sys
import os
import json
import hashlib
import time
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

# Ensure site-packages fallback if required
for p in [
    r"C:\Users\aryab\Coding\CV\myenv\Lib\site-packages",
    r"C:\Users\aryab\Coding\AI_Model_Registry\.venv\Lib\site-packages"
]:
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.cnn_adapter import CNNAdapter, CHECKPOINT_V1
from scripts.dataset_protocol import load_class_names

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = REPO_ROOT / "data" / "manifests"
CONFIG_DIR = REPO_ROOT / "models" / "configs"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"
EVAL_DATA_DIR = REPO_ROOT / "data" / "evaluation"

EXPECTED_V1_SHA256 = "e48a4d2f0562282d930bc0583017a45ad243083b38e102aa5eacfd401b6fcabb"


def compute_sha256(file_path: Path) -> str:
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_checkpoint_integrity() -> str:
    if not CHECKPOINT_V1.exists():
        raise FileNotFoundError(f"CNN v1 checkpoint not found at {CHECKPOINT_V1}")
    sha = compute_sha256(CHECKPOINT_V1)
    if sha != EXPECTED_V1_SHA256:
        raise ValueError(f"Checksum mismatch for CNN v1! Expected {EXPECTED_V1_SHA256}, got {sha}")
    print(f"Verified CNN v1 checkpoint SHA-256: {sha}")
    return sha


def evaluate_plantvillage_val(
    adapter: CNNAdapter,
    class_names: List[str],
    batch_size: int = 64
) -> Dict[str, Any]:
    print("\n" + "=" * 60)
    print("EVALUATING CNN v1 ON PLANTVILLAGE VALIDATION SET")
    print("=" * 60)

    val_manifest_path = MANIFEST_DIR / "plantvillage_val.json"
    if not val_manifest_path.exists():
        raise FileNotFoundError(f"Manifest missing at {val_manifest_path}")

    with open(val_manifest_path, "r", encoding="utf-8") as f:
        val_data = json.load(f)

    samples = val_data["samples"]
    print(f"Loaded {len(samples)} validation samples from {val_manifest_path.name}")
    assert len(samples) == 8146, f"Expected 8146 samples, found {len(samples)}"

    img_paths = [REPO_ROOT / s["relative_path"] for s in samples]
    y_true = np.array([s["class_index"] for s in samples], dtype=np.int64)

    t0 = time.time()
    preds = adapter.predict_batch(img_paths, batch_size=batch_size)
    elapsed = time.time() - t0
    y_pred = preds["predicted_indices"]
    probs = preds["probabilities"]

    print(f"Inference completed in {elapsed:.2f}s ({len(samples)/elapsed:.1f} img/s)")

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_wt, rec_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    prec_cls, rec_cls, f1_cls, supp_cls = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    per_class_metrics = {}
    for i, cname in enumerate(class_names):
        per_class_metrics[cname] = {
            "class_index": i,
            "precision": float(prec_cls[i]),
            "recall": float(rec_cls[i]),
            "f1": float(f1_cls[i]),
            "support": int(supp_cls[i])
        }

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    print(f"PlantVillage Val Accuracy:  {acc:.4f} ({acc*100:.2f}%)")
    print(f"PlantVillage Val Macro-F1:  {f1_macro:.4f}")
    print(f"PlantVillage Val Weighted-F1: {f1_wt:.4f}")

    # Build prediction records
    prediction_records = []
    for i, s in enumerate(samples):
        conf = float(probs[i, y_pred[i]])
        prediction_records.append({
            "image_id": s["filename"],
            "relative_path": s["relative_path"],
            "true_class_name": s["class_name"],
            "true_class_index": int(s["class_index"]),
            "predicted_class_name": class_names[y_pred[i]],
            "predicted_class_index": int(y_pred[i]),
            "confidence": conf,
            "correct": bool(y_pred[i] == y_true[i])
        })

    # Save metrics JSON
    metrics_out = {
        "model_name": "EfficientNet-B4_CNN_v1",
        "checkpoint": "archive/increment_1_cnn/best_model.pth",
        "dataset": "PlantVillage",
        "split": "val",
        "num_samples": len(samples),
        "num_classes": len(class_names),
        "val_accuracy": acc,
        "val_macro_precision": float(prec_macro),
        "val_macro_recall": float(rec_macro),
        "val_macro_f1": float(f1_macro),
        "val_weighted_f1": float(f1_wt),
        "inference_time_sec": elapsed,
        "throughput_img_per_sec": len(samples) / elapsed,
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": cm.tolist()
    }

    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    out_path = CONFIG_DIR / "cnn_v1_plantvillage_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"Saved PlantVillage metrics to {out_path}")

    # Save prediction records
    EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    preds_out_path = EVAL_DATA_DIR / "cnn_v1_plantvillage_predictions.json"
    with open(preds_out_path, "w", encoding="utf-8") as f:
        json.dump(prediction_records, f, indent=2)
    print(f"Saved PlantVillage predictions to {preds_out_path}")

    # Plot Confusion Matrix
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cm_path = FIGURES_DIR / "cnn_v1_plantvillage_confusion_matrix.png"
    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax, label="Sample Count")
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=[c[:15] for c in class_names],
        yticklabels=[c[:15] for c in class_names],
        title=f"CNN v1 (EfficientNet-B4) PlantVillage Validation Confusion Matrix\nAccuracy: {acc:.2%}, Macro-F1: {f1_macro:.4f}",
        ylabel="True Class",
        xlabel="Predicted Class"
    )
    plt.setp(ax.get_xticklabels(), rotation=90, ha="right", rotation_mode="anchor", fontsize=8)
    plt.setp(ax.get_yticklabels(), fontsize=8)
    plt.tight_layout()
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Saved PlantVillage confusion matrix figure to {cm_path}")

    return metrics_out


def evaluate_plantdoc_benchmarks(
    adapter: CNNAdapter,
    class_names: List[str],
    batch_size: int = 32
) -> Dict[str, Any]:
    print("\n" + "=" * 60)
    print("EVALUATING CNN v1 ON PLANTDOC FIELD BENCHMARK")
    print("=" * 60)

    doc_manifest_path = MANIFEST_DIR / "plantdoc_test.json"
    if not doc_manifest_path.exists():
        raise FileNotFoundError(f"PlantDoc manifest missing at {doc_manifest_path}")

    with open(doc_manifest_path, "r", encoding="utf-8") as f:
        doc_manifest = json.load(f)

    all_samples = doc_manifest["samples"]
    print(f"Total PlantDoc test samples in manifest: {len(all_samples)}")
    assert len(all_samples) == 236, f"Expected 236 test samples, got {len(all_samples)}"

    # Record excluded images
    unmapped_samples = [s for s in all_samples if not s["is_mapped"]]
    print(f"Unmapped samples excluded from benchmark: {len(unmapped_samples)}")
    excluded_records = []
    for s in unmapped_samples:
        excluded_records.append({
            "image_id": s["filename"],
            "relative_path": s["relative_path"],
            "original_class": s["original_class"],
            "exclusion_reason": "No direct equivalent class in PlantVillage taxonomy (unmapped class)"
        })

    # Save excluded samples audit record
    EVAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(EVAL_DATA_DIR / "plantdoc_excluded_samples.json", "w", encoding="utf-8") as f:
        json.dump(excluded_records, f, indent=2)

    # Filter to mapped samples
    mapped_samples = [s for s in all_samples if s["is_mapped"]]
    print(f"Total mapped PlantDoc test samples: {len(mapped_samples)}")
    assert len(mapped_samples) == 219, f"Expected 219 mapped samples, got {len(mapped_samples)}"

    # Identify mapped classes
    mapped_classes = sorted(list(set(s["mapped_plantvillage_class"] for s in mapped_samples)))
    mapped_class_to_idx = {c: class_names.index(c) for c in mapped_classes}
    mapped_indices = [mapped_class_to_idx[c] for c in mapped_classes]
    print(f"Unique mapped classes represented: {len(mapped_classes)} (out of 38 PV classes)")
    assert len(mapped_classes) == 25, f"Expected 25 mapped classes, got {len(mapped_classes)}"

    # Batch inference on all 219 mapped samples
    img_paths = [REPO_ROOT / s["relative_path"] for s in mapped_samples]
    t0 = time.time()
    preds = adapter.predict_batch(img_paths, batch_size=batch_size)
    elapsed = time.time() - t0
    y_pred = preds["predicted_indices"]
    probs = preds["probabilities"]
    print(f"PlantDoc inference completed in {elapsed:.2f}s ({len(mapped_samples)/elapsed:.1f} img/s)")

    # Build prediction records for all 219 images
    pred_records = []
    for i, s in enumerate(mapped_samples):
        true_idx = int(s["mapped_class_index"])
        pred_idx = int(y_pred[i])
        conf = float(probs[i, pred_idx])
        is_dup = bool(s.get("is_duplicate_with_train", False))
        has_conflict = bool(s.get("has_label_conflict", False))

        pred_records.append({
            "image_id": s["filename"],
            "relative_path": s["relative_path"],
            "original_class": s["original_class"],
            "mapped_ground_truth_class": s["mapped_plantvillage_class"],
            "mapped_ground_truth_index": true_idx,
            "predicted_class_name": class_names[pred_idx],
            "predicted_class_index": pred_idx,
            "confidence": conf,
            "correct": bool(pred_idx == true_idx),
            "predicted_is_mapped_class": bool(pred_idx in mapped_indices),
            "is_duplicate_with_train": is_dup,
            "has_label_conflict": has_conflict,
            "variants": {
                "full_mapped": True,
                "conflict_excluded": not has_conflict,
                "fully_deduplicated": not is_dup
            }
        })

    with open(EVAL_DATA_DIR / "cnn_v1_plantdoc_predictions.json", "w", encoding="utf-8") as f:
        json.dump(pred_records, f, indent=2)
    print(f"Saved PlantDoc prediction records to {EVAL_DATA_DIR / 'cnn_v1_plantdoc_predictions.json'}")

    # Define the 3 variants
    variants_def = [
        {
            "name": "full_mapped",
            "file_suffix": "full",
            "filter_fn": lambda r: True,
            "expected_count": 219,
            "desc": "All 219 mapped PlantDoc test images (25 classes)"
        },
        {
            "name": "conflict_excluded",
            "file_suffix": "conflict_excluded",
            "filter_fn": lambda r: not r["has_label_conflict"],
            "expected_count": 211,
            "desc": "211 mapped PlantDoc test images (excludes 8 contradictory-label duplicates)"
        },
        {
            "name": "fully_deduplicated",
            "file_suffix": "deduplicated",
            "filter_fn": lambda r: not r["is_duplicate_with_train"],
            "expected_count": 208,
            "desc": "208 mapped PlantDoc test images (excludes all 11 train-test duplicates)"
        }
    ]

    all_variant_metrics = {}

    for vdef in variants_def:
        vname = vdef["name"]
        suffix = vdef["file_suffix"]
        vrecords = [r for r in pred_records if vdef["filter_fn"](r)]
        print(f"\n--- Benchmark Variant: {vname} ({len(vrecords)} samples) ---")
        assert len(vrecords) == vdef["expected_count"], (
            f"Variant {vname} count mismatch! Expected {vdef['expected_count']}, got {len(vrecords)}"
        )

        y_true_v = np.array([r["mapped_ground_truth_index"] for r in vrecords], dtype=np.int64)
        y_pred_v = np.array([r["predicted_class_index"] for r in vrecords], dtype=np.int64)

        # Accuracy: predictions into unsupported classes naturally count as incorrect (yt != yp)
        acc_v = float(accuracy_score(y_true_v, y_pred_v))
        correct_count = int(np.sum(y_true_v == y_pred_v))

        # Check unsupported predictions
        unsupported_count = int(np.sum([p not in mapped_indices for p in y_pred_v]))
        print(f"Accuracy: {acc_v:.4f} ({correct_count}/{len(vrecords)}) | Unsupported class preds: {unsupported_count}")

        # Metrics over 25 mapped classes
        # By passing labels=mapped_indices, precision/recall/F1 are computed for each of the 25 classes.
        # Predictions falling into unmapped classes are in the denominator of recall (FN) for the true class.
        prec_cls, rec_cls, f1_cls, supp_cls = precision_recall_fscore_support(
            y_true_v, y_pred_v, labels=mapped_indices, average=None, zero_division=0
        )
        prec_macro = float(np.mean(prec_cls))
        rec_macro = float(np.mean(rec_cls))
        f1_macro = float(np.mean(f1_cls))

        total_supp = float(np.sum(supp_cls))
        f1_weighted = float(np.sum(f1_cls * supp_cls) / total_supp) if total_supp > 0 else 0.0

        per_class_metrics = {}
        for idx_in_mapped, cname in enumerate(mapped_classes):
            orig_idx = mapped_indices[idx_in_mapped]
            per_class_metrics[cname] = {
                "class_index": orig_idx,
                "precision": float(prec_cls[idx_in_mapped]),
                "recall": float(rec_cls[idx_in_mapped]),
                "f1": float(f1_cls[idx_in_mapped]),
                "support": int(supp_cls[idx_in_mapped])
            }

        # Confusion matrix: 25 mapped classes + 26th column for "Other_Unmapped_PV_Classes"
        # Standard 25x25 confusion matrix
        cm_25 = confusion_matrix(y_true_v, y_pred_v, labels=mapped_indices)

        # Count unmapped predictions per true class row
        unmapped_per_row = np.zeros(len(mapped_indices), dtype=np.int64)
        for i_sample, r in enumerate(vrecords):
            if r["predicted_class_index"] not in mapped_indices:
                row_idx = mapped_indices.index(r["mapped_ground_truth_index"])
                unmapped_per_row[row_idx] += 1

        # Extended 25x26 matrix ensuring row sums strictly equal true class support
        cm_extended = np.hstack([cm_25, unmapped_per_row[:, np.newaxis]])

        variant_metrics = {
            "model_name": "EfficientNet-B4_CNN_v1",
            "checkpoint": "archive/increment_1_cnn/best_model.pth",
            "benchmark_variant": vname,
            "description": vdef["desc"],
            "dataset": "PlantDoc",
            "split": "test",
            "num_samples": len(vrecords),
            "correct_predictions": correct_count,
            "num_mapped_classes": len(mapped_classes),
            "predictions_in_unmapped_classes": unsupported_count,
            "accuracy": acc_v,
            "macro_precision": prec_macro,
            "macro_recall": rec_macro,
            "macro_f1": f1_macro,
            "weighted_f1": f1_weighted,
            "mapped_class_names": mapped_classes,
            "per_class_metrics": per_class_metrics,
            "confusion_matrix_25x25": cm_25.tolist(),
            "confusion_matrix_25x26_with_unmapped_col": cm_extended.tolist()
        }

        # Save metrics JSON
        out_json_path = CONFIG_DIR / f"cnn_v1_plantdoc_{suffix}_metrics.json"
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(variant_metrics, f, indent=2)
        print(f"Saved {vname} metrics to {out_json_path}")

        # Plot Confusion Matrix
        cm_fig_path = FIGURES_DIR / f"cnn_v1_plantdoc_{suffix}_confusion_matrix.png"
        short_names = [c[:18] for c in mapped_classes]
        col_names = short_names + ["Other Unmapped"]

        fig, ax = plt.subplots(figsize=(15, 12))
        im = ax.imshow(cm_extended, interpolation='nearest', cmap=plt.cm.Greens)
        ax.figure.colorbar(im, ax=ax, label="Sample Count")
        ax.set(
            xticks=np.arange(len(col_names)),
            yticks=np.arange(len(short_names)),
            xticklabels=col_names,
            yticklabels=short_names,
            title=f"CNN v1 (Zero-Shot) PlantDoc [{vname}] Confusion Matrix\nSamples: {len(vrecords)}, Accuracy: {acc_v:.2%}, Macro-F1: {f1_macro:.4f}",
            ylabel="True Class (PlantDoc Ground Truth)",
            xlabel="Predicted Class (including 13 Unmapped PV Classes)"
        )
        plt.setp(ax.get_xticklabels(), rotation=90, ha="right", rotation_mode="anchor", fontsize=8)
        plt.setp(ax.get_yticklabels(), fontsize=8)
        for r_i in range(cm_extended.shape[0]):
            for c_j in range(cm_extended.shape[1]):
                val = cm_extended[r_i, c_j]
                if val > 0:
                    color = "white" if val > cm_extended.max() / 2 else "black"
                    ax.text(c_j, r_i, str(val), ha="center", va="center", color=color, fontsize=7)
        plt.tight_layout()
        plt.savefig(cm_fig_path, dpi=200)
        plt.close()
        print(f"Saved {vname} confusion matrix figure to {cm_fig_path}")

        all_variant_metrics[vname] = variant_metrics

    return all_variant_metrics


def main():
    sha = verify_checkpoint_integrity()
    class_names = load_class_names()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CNNAdapter for evaluation on device: {device}")
    adapter = CNNAdapter.load_v1(device=device)

    # 1. Evaluate PlantVillage Validation
    pv_metrics = evaluate_plantvillage_val(adapter, class_names, batch_size=64)

    # 2. Evaluate PlantDoc Field Benchmark
    pd_metrics = evaluate_plantdoc_benchmarks(adapter, class_names, batch_size=32)

    print("\n" + "=" * 60)
    print("ALL CNN v1 EVALUATIONS COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()
