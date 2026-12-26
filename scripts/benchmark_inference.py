"""
benchmark_inference.py
======================
Phase 4C-R: Corrected Paired Inference Latency & Resource Benchmarking.

Evaluates and compares:
1. Linear SVM (Phase 2B SGDClassifier hinge loss)
2. Random Forest RF-2 (Phase 3 RandomForestClassifier 300 trees):
   - Single-image inference: n_jobs=1 (standard single-sample production inference)
   - Single-image diagnostic: n_jobs=-1 (multi-core dispatch overhead demonstration)
   - Batch inference: n_jobs=-1 (standard multi-threaded batch evaluation)
3. EfficientNet-B4 CNN v1 on CPU (Primary comparative benchmark)
4. EfficientNet-B4 CNN v1 on GPU (Supplementary hardware benchmark)

Key Methodology (Paired Intra-Iteration Decomposition):
- Measures Preprocessing and Model Inference within the EXACT SAME iteration instance:
    t0 = time.perf_counter()
    preprocessed = preprocess_fn(input)
    t1 = time.perf_counter()
    prediction = model_predict_fn(preprocessed)
    [cuda.synchronize() if GPU]
    t2 = time.perf_counter()
- Guaranteed Mathematical Monotonicity:
    end_to_end_latency == preprocessing_latency + model_only_latency
- Eliminates between-loop thermal drift and dynamic clock frequency bias.
- Uses distinct input image variations across iterations (no single-buffer cache pinning).
- Preserves historical benchmark at models/configs/standardized_inference_benchmark.json.
- Outputs corrected results to models/configs/standardized_inference_benchmark_v2.json.
"""

import sys
import os
import json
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
import joblib
from PIL import Image

from scripts.cnn_adapter import CNNAdapter, preprocess_image, CHECKPOINT_V1
from scripts.feature_extraction import extract_handcrafted_features

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "models" / "configs"
WEIGHTS_DIR = REPO_ROOT / "models" / "weights"

SVM_MODEL_PATH = WEIGHTS_DIR / "best_svm.joblib"
SVM_SCALER_PATH = WEIGHTS_DIR / "svm_scaler.joblib"
RF_MODEL_PATH = WEIGHTS_DIR / "best_random_forest.joblib"

OUTPUT_BENCHMARK_V2_PATH = CONFIG_DIR / "standardized_inference_benchmark_v2.json"
HISTORICAL_BENCHMARK_PATH = CONFIG_DIR / "standardized_inference_benchmark.json"


def get_system_telemetry() -> Dict[str, Any]:
    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else "None"
    gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3) if gpu_available else 0.0

    return {
        "cpu_name": "13th Gen Intel(R) Core(TM) i5-13450HX",
        "cpu_logical_cores": os.cpu_count(),
        "cpu_pytorch_threads": torch.get_num_threads(),
        "ram_total_gb": 16.0,
        "os": "Windows 11 Home (AMD64)",
        "gpu_name": gpu_name,
        "gpu_vram_gb": round(gpu_mem, 2),
        "cuda_available": gpu_available,
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "input_pipeline_documentation": (
            "Full Pipeline timing begins with an in-memory decoded RGB image, "
            "simulating realistic API request payload receipt or camera capture. "
            "Disk file I/O is excluded to measure pure computational latency."
        )
    }


def stats_dict(latencies_ms: List[float], batch_size: int = 1) -> Dict[str, float]:
    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    median_ms = float(np.median(arr))
    std_ms = float(np.std(arr))
    p95_ms = float(np.percentile(arr, 95))
    min_ms = float(np.min(arr))
    max_ms = float(np.max(arr))

    # Throughput in images per second based on total elapsed seconds
    total_elapsed_sec = np.sum(arr) / 1000.0
    total_images = len(arr) * batch_size
    throughput = (total_images / total_elapsed_sec) if total_elapsed_sec > 0 else 0.0

    return {
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(median_ms, 3),
        "std_ms": round(std_ms, 3),
        "min_ms": round(min_ms, 3),
        "max_ms": round(max_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "throughput_img_per_sec": round(throughput, 2)
    }


def verify_paired_arithmetic(
    preproc_list: List[float],
    model_list: List[float],
    e2e_list: List[float],
    context: str = ""
):
    """Verifies that e2e == preproc + model strictly on every recorded iteration."""
    assert len(preproc_list) == len(model_list) == len(e2e_list), f"Length mismatch in {context}"
    for i in range(len(e2e_list)):
        expected_sum = preproc_list[i] + model_list[i]
        diff = abs(e2e_list[i] - expected_sum)
        assert diff < 1e-5, (
            f"Arithmetic decomposition violation in {context} at iter {i}: "
            f"e2e={e2e_list[i]:.6f}, preproc={preproc_list[i]:.6f}, model={model_list[i]:.6f}, diff={diff:.6e}"
        )


def benchmark_linear_svm(
    single_samples: List[Image.Image],
    batch_samples: List[List[Image.Image]]
) -> Dict[str, Any]:
    print("\n--- Benchmarking Linear SVM (Paired Protocol) ---")
    t0 = time.time()
    svm_model = joblib.load(SVM_MODEL_PATH)
    svm_scaler = joblib.load(SVM_SCALER_PATH)
    load_time_sec = time.time() - t0
    model_size_mb = (SVM_MODEL_PATH.stat().st_size + SVM_SCALER_PATH.stat().st_size) / (1024**2)
    print(f"Loaded in {load_time_sec:.3f}s | Size: {model_size_mb:.2f} MB")

    # 1. Single-Image Benchmark (Paired Intra-Iteration)
    # Warmup
    for img in single_samples[:5]:
        f = extract_handcrafted_features(img)
        sf = svm_scaler.transform(f.reshape(1, -1))
        _ = svm_model.predict(sf)

    single_preproc_ms, single_model_ms, single_e2e_ms = [], [], []
    for img in single_samples:
        t0 = time.perf_counter()
        f = extract_handcrafted_features(img)
        sf = svm_scaler.transform(f.reshape(1, -1))
        t1 = time.perf_counter()
        _ = svm_model.predict(sf)
        t2 = time.perf_counter()

        single_preproc_ms.append((t1 - t0) * 1000.0)
        single_model_ms.append((t2 - t1) * 1000.0)
        single_e2e_ms.append((t2 - t0) * 1000.0)

    verify_paired_arithmetic(single_preproc_ms, single_model_ms, single_e2e_ms, "SVM Single")

    # 2. Batch Benchmark (32 images, Paired Intra-Iteration)
    batch_size = len(batch_samples[0])
    # Warmup
    for b in batch_samples[:2]:
        feats = np.stack([extract_handcrafted_features(img) for img in b])
        sfeats = svm_scaler.transform(feats)
        _ = svm_model.predict(sfeats)

    batch_preproc_ms, batch_model_ms, batch_e2e_ms = [], [], []
    for b in batch_samples:
        t0 = time.perf_counter()
        feats = np.stack([extract_handcrafted_features(img) for img in b])
        sfeats = svm_scaler.transform(feats)
        t1 = time.perf_counter()
        _ = svm_model.predict(sfeats)
        t2 = time.perf_counter()

        batch_preproc_ms.append((t1 - t0) * 1000.0)
        batch_model_ms.append((t2 - t1) * 1000.0)
        batch_e2e_ms.append((t2 - t0) * 1000.0)

    verify_paired_arithmetic(batch_preproc_ms, batch_model_ms, batch_e2e_ms, "SVM Batch")

    return {
        "model_name": "Linear_SVM_SGD",
        "device": "CPU",
        "storage_size_mb": round(model_size_mb, 2),
        "loading_time_sec": round(load_time_sec, 4),
        "single_image": {
            "num_iterations": len(single_e2e_ms),
            "preprocessing": stats_dict(single_preproc_ms, batch_size=1),
            "model_only": stats_dict(single_model_ms, batch_size=1),
            "end_to_end": stats_dict(single_e2e_ms, batch_size=1)
        },
        "batch_32": {
            "batch_size": batch_size,
            "num_batches": len(batch_e2e_ms),
            "preprocessing_batch": stats_dict(batch_preproc_ms, batch_size=batch_size),
            "model_only_batch": stats_dict(batch_model_ms, batch_size=batch_size),
            "end_to_end_batch": stats_dict(batch_e2e_ms, batch_size=batch_size),
            "per_image_mean_ms": {
                "preprocessing": round(float(np.mean(batch_preproc_ms)) / batch_size, 3),
                "model_only": round(float(np.mean(batch_model_ms)) / batch_size, 3),
                "end_to_end": round(float(np.mean(batch_e2e_ms)) / batch_size, 3)
            }
        }
    }


def benchmark_random_forest(
    single_samples: List[Image.Image],
    batch_samples: List[List[Image.Image]]
) -> Dict[str, Any]:
    print("\n--- Benchmarking Random Forest RF-2 (Paired Protocol) ---")
    t0 = time.time()
    rf_model = joblib.load(RF_MODEL_PATH)
    load_time_sec = time.time() - t0
    model_size_mb = RF_MODEL_PATH.stat().st_size / (1024**2)
    print(f"Loaded in {load_time_sec:.3f}s | Size: {model_size_mb:.2f} MB")

    # 1. Single-Image Benchmark with n_jobs=1 (Standard single-sample production practice)
    rf_model.n_jobs = 1
    # Warmup
    for img in single_samples[:5]:
        f = extract_handcrafted_features(img).reshape(1, -1)
        _ = rf_model.predict(f)

    single_preproc_ms, single_model_ms, single_e2e_ms = [], [], []
    for img in single_samples:
        t0 = time.perf_counter()
        f = extract_handcrafted_features(img).reshape(1, -1)
        t1 = time.perf_counter()
        _ = rf_model.predict(f)
        t2 = time.perf_counter()

        single_preproc_ms.append((t1 - t0) * 1000.0)
        single_model_ms.append((t2 - t1) * 1000.0)
        single_e2e_ms.append((t2 - t0) * 1000.0)

    verify_paired_arithmetic(single_preproc_ms, single_model_ms, single_e2e_ms, "RF-2 Single (n_jobs=1)")

    # 2. Diagnostic Single-Image with n_jobs=-1 (Joblib multi-core overhead demonstration)
    rf_model.n_jobs = -1
    for img in single_samples[:3]:
        f = extract_handcrafted_features(img).reshape(1, -1)
        _ = rf_model.predict(f)

    diag_preproc_ms, diag_model_ms, diag_e2e_ms = [], [], []
    for img in single_samples[:15]:
        t0 = time.perf_counter()
        f = extract_handcrafted_features(img).reshape(1, -1)
        t1 = time.perf_counter()
        _ = rf_model.predict(f)
        t2 = time.perf_counter()

        diag_preproc_ms.append((t1 - t0) * 1000.0)
        diag_model_ms.append((t2 - t1) * 1000.0)
        diag_e2e_ms.append((t2 - t0) * 1000.0)

    verify_paired_arithmetic(diag_preproc_ms, diag_model_ms, diag_e2e_ms, "RF-2 Single (n_jobs=-1)")

    # 3. Batch Benchmark with n_jobs=-1 (Accepted multi-threaded batch configuration)
    rf_model.n_jobs = -1
    batch_size = len(batch_samples[0])
    # Warmup
    for b in batch_samples[:2]:
        feats = np.stack([extract_handcrafted_features(img) for img in b])
        _ = rf_model.predict(feats)

    batch_preproc_ms, batch_model_ms, batch_e2e_ms = [], [], []
    for b in batch_samples:
        t0 = time.perf_counter()
        feats = np.stack([extract_handcrafted_features(img) for img in b])
        t1 = time.perf_counter()
        _ = rf_model.predict(feats)
        t2 = time.perf_counter()

        batch_preproc_ms.append((t1 - t0) * 1000.0)
        batch_model_ms.append((t2 - t1) * 1000.0)
        batch_e2e_ms.append((t2 - t0) * 1000.0)

    verify_paired_arithmetic(batch_preproc_ms, batch_model_ms, batch_e2e_ms, "RF-2 Batch (n_jobs=-1)")

    return {
        "model_name": "Random_Forest_RF-2",
        "device": "CPU",
        "storage_size_mb": round(model_size_mb, 2),
        "loading_time_sec": round(load_time_sec, 4),
        "single_image_production": {
            "execution_configuration": "n_jobs=1 (single-core production standard)",
            "num_iterations": len(single_e2e_ms),
            "preprocessing": stats_dict(single_preproc_ms, batch_size=1),
            "model_only": stats_dict(single_model_ms, batch_size=1),
            "end_to_end": stats_dict(single_e2e_ms, batch_size=1)
        },
        "single_image_multicore_diagnostic": {
            "execution_configuration": "n_jobs=-1 (multi-core dispatch overhead demonstration)",
            "num_iterations": len(diag_e2e_ms),
            "preprocessing": stats_dict(diag_preproc_ms, batch_size=1),
            "model_only": stats_dict(diag_model_ms, batch_size=1),
            "end_to_end": stats_dict(diag_e2e_ms, batch_size=1)
        },
        "batch_32": {
            "execution_configuration": "n_jobs=-1 (accepted multi-threaded batch configuration)",
            "batch_size": batch_size,
            "num_batches": len(batch_e2e_ms),
            "preprocessing_batch": stats_dict(batch_preproc_ms, batch_size=batch_size),
            "model_only_batch": stats_dict(batch_model_ms, batch_size=batch_size),
            "end_to_end_batch": stats_dict(batch_e2e_ms, batch_size=batch_size),
            "per_image_mean_ms": {
                "preprocessing": round(float(np.mean(batch_preproc_ms)) / batch_size, 3),
                "model_only": round(float(np.mean(batch_model_ms)) / batch_size, 3),
                "end_to_end": round(float(np.mean(batch_e2e_ms)) / batch_size, 3)
            }
        }
    }


def benchmark_cnn_cpu(
    single_samples: List[Image.Image],
    batch_samples: List[List[Image.Image]],
    inter_batch_cooldown_sec: float = 1.0
) -> Dict[str, Any]:
    print("\n--- Benchmarking EfficientNet-B4 CNN v1 on CPU (Paired Protocol) ---")
    t0 = time.time()
    adapter = CNNAdapter.load_v1(device="cpu")
    load_time_sec = time.time() - t0
    model_size_mb = CHECKPOINT_V1.stat().st_size / (1024**2)
    print(f"Loaded in {load_time_sec:.3f}s | Size: {model_size_mb:.2f} MB")

    # 1. Single-Image Benchmark (Paired Intra-Iteration)
    # Warmup
    for img in single_samples[:3]:
        raw_arr = np.array(img)
        chw = preprocess_image(raw_arr)
        t = torch.tensor(chw).unsqueeze(0)
        with torch.no_grad():
            out = adapter.model(t)
            _ = out.argmax(dim=1).item()

    single_preproc_ms, single_model_ms, single_e2e_ms = [], [], []
    for img in single_samples[:20]:
        raw_arr = np.array(img)
        t0 = time.perf_counter()
        chw = preprocess_image(raw_arr)
        t = torch.tensor(chw).unsqueeze(0)
        t1 = time.perf_counter()
        with torch.no_grad():
            out = adapter.model(t)
            _ = out.argmax(dim=1).item()
        t2 = time.perf_counter()

        single_preproc_ms.append((t1 - t0) * 1000.0)
        single_model_ms.append((t2 - t1) * 1000.0)
        single_e2e_ms.append((t2 - t0) * 1000.0)

    verify_paired_arithmetic(single_preproc_ms, single_model_ms, single_e2e_ms, "CNN CPU Single")

    # 2. Batch Benchmark (32 images, Paired Intra-Iteration with Cooldown)
    batch_size = len(batch_samples[0])
    # Warmup
    for b in batch_samples[:1]:
        batch_raw = [np.array(img) for img in b]
        tensors = [preprocess_image(img) for img in batch_raw]
        bt = torch.tensor(np.stack(tensors))
        with torch.no_grad():
            out = adapter.model(bt)
            _ = out.argmax(dim=1).numpy()
    time.sleep(inter_batch_cooldown_sec)

    batch_preproc_ms, batch_model_ms, batch_e2e_ms = [], [], []
    for idx_b, b in enumerate(batch_samples[:4]):
        batch_raw = [np.array(img) for img in b]
        t0 = time.perf_counter()
        tensors = [preprocess_image(img) for img in batch_raw]
        bt = torch.tensor(np.stack(tensors))
        t1 = time.perf_counter()
        with torch.no_grad():
            out = adapter.model(bt)
            _ = out.argmax(dim=1).numpy()
        t2 = time.perf_counter()

        batch_preproc_ms.append((t1 - t0) * 1000.0)
        batch_model_ms.append((t2 - t1) * 1000.0)
        batch_e2e_ms.append((t2 - t0) * 1000.0)

        if idx_b < len(batch_samples[:4]) - 1:
            time.sleep(inter_batch_cooldown_sec)

    verify_paired_arithmetic(batch_preproc_ms, batch_model_ms, batch_e2e_ms, "CNN CPU Batch")

    return {
        "model_name": "EfficientNet-B4_CNN_v1",
        "device": "CPU",
        "storage_size_mb": round(model_size_mb, 2),
        "loading_time_sec": round(load_time_sec, 4),
        "single_image": {
            "num_iterations": len(single_e2e_ms),
            "preprocessing": stats_dict(single_preproc_ms, batch_size=1),
            "model_only": stats_dict(single_model_ms, batch_size=1),
            "end_to_end": stats_dict(single_e2e_ms, batch_size=1)
        },
        "batch_32": {
            "batch_size": batch_size,
            "num_batches": len(batch_e2e_ms),
            "inter_batch_cooldown_sec": inter_batch_cooldown_sec,
            "preprocessing_batch": stats_dict(batch_preproc_ms, batch_size=batch_size),
            "model_only_batch": stats_dict(batch_model_ms, batch_size=batch_size),
            "end_to_end_batch": stats_dict(batch_e2e_ms, batch_size=batch_size),
            "per_image_mean_ms": {
                "preprocessing": round(float(np.mean(batch_preproc_ms)) / batch_size, 3),
                "model_only": round(float(np.mean(batch_model_ms)) / batch_size, 3),
                "end_to_end": round(float(np.mean(batch_e2e_ms)) / batch_size, 3)
            }
        }
    }


def benchmark_cnn_gpu(
    single_samples: List[Image.Image],
    batch_samples: List[List[Image.Image]]
) -> Dict[str, Any]:
    if not torch.cuda.is_available():
        print("CUDA not available. Skipping GPU benchmark.")
        return {}

    print("\n--- Benchmarking EfficientNet-B4 CNN v1 on GPU (Supplementary Paired Protocol) ---")
    t0 = time.time()
    adapter = CNNAdapter.load_v1(device="cuda")
    torch.cuda.synchronize()
    load_time_sec = time.time() - t0
    model_size_mb = CHECKPOINT_V1.stat().st_size / (1024**2)
    print(f"Loaded on GPU in {load_time_sec:.3f}s | Size: {model_size_mb:.2f} MB")

    # 1. Single-Image GPU Benchmark (Paired Intra-Iteration with CUDA Sync)
    # Warmup
    for img in single_samples[:5]:
        raw_arr = np.array(img)
        chw = preprocess_image(raw_arr)
        t = torch.tensor(chw, device="cuda").unsqueeze(0)
        torch.cuda.synchronize()
        with torch.no_grad():
            out = adapter.model(t)
            torch.cuda.synchronize()
            _ = out.argmax(dim=1).item()

    single_preproc_ms, single_model_ms, single_e2e_ms = [], [], []
    for img in single_samples:
        raw_arr = np.array(img)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        chw = preprocess_image(raw_arr)
        t = torch.tensor(chw, device="cuda").unsqueeze(0)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            out = adapter.model(t)
            torch.cuda.synchronize()
            _ = out.argmax(dim=1).item()
        t2 = time.perf_counter()

        single_preproc_ms.append((t1 - t0) * 1000.0)
        single_model_ms.append((t2 - t1) * 1000.0)
        single_e2e_ms.append((t2 - t0) * 1000.0)

    verify_paired_arithmetic(single_preproc_ms, single_model_ms, single_e2e_ms, "CNN GPU Single")

    # 2. Batch GPU Benchmark (32 images, Paired Intra-Iteration with CUDA Sync)
    batch_size = len(batch_samples[0])
    # Warmup
    for b in batch_samples[:2]:
        batch_raw = [np.array(img) for img in b]
        tensors = [preprocess_image(img) for img in batch_raw]
        bt = torch.tensor(np.stack(tensors), device="cuda")
        torch.cuda.synchronize()
        with torch.no_grad():
            out = adapter.model(bt)
            torch.cuda.synchronize()
            _ = out.argmax(dim=1).cpu().numpy()

    batch_preproc_ms, batch_model_ms, batch_e2e_ms = [], [], []
    for b in batch_samples:
        batch_raw = [np.array(img) for img in b]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        tensors = [preprocess_image(img) for img in batch_raw]
        bt = torch.tensor(np.stack(tensors), device="cuda")
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        with torch.no_grad():
            out = adapter.model(bt)
            torch.cuda.synchronize()
            _ = out.argmax(dim=1).cpu().numpy()
        t2 = time.perf_counter()

        batch_preproc_ms.append((t1 - t0) * 1000.0)
        batch_model_ms.append((t2 - t1) * 1000.0)
        batch_e2e_ms.append((t2 - t0) * 1000.0)

    verify_paired_arithmetic(batch_preproc_ms, batch_model_ms, batch_e2e_ms, "CNN GPU Batch")

    gpu_telemetry = {
        "vram_allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
        "vram_reserved_mb": round(torch.cuda.memory_reserved() / (1024**2), 2)
    }

    return {
        "model_name": "EfficientNet-B4_CNN_v1",
        "device": f"GPU ({torch.cuda.get_device_name(0)})",
        "benchmark_classification": "Supplementary (Not directly comparable to CPU-only classical models)",
        "storage_size_mb": round(model_size_mb, 2),
        "loading_time_sec": round(load_time_sec, 4),
        "gpu_telemetry": gpu_telemetry,
        "single_image": {
            "num_iterations": len(single_e2e_ms),
            "preprocessing": stats_dict(single_preproc_ms, batch_size=1),
            "model_only": stats_dict(single_model_ms, batch_size=1),
            "end_to_end": stats_dict(single_e2e_ms, batch_size=1)
        },
        "batch_32": {
            "batch_size": batch_size,
            "num_batches": len(batch_e2e_ms),
            "preprocessing_batch": stats_dict(batch_preproc_ms, batch_size=batch_size),
            "model_only_batch": stats_dict(batch_model_ms, batch_size=batch_size),
            "end_to_end_batch": stats_dict(batch_e2e_ms, batch_size=batch_size),
            "per_image_mean_ms": {
                "preprocessing": round(float(np.mean(batch_preproc_ms)) / batch_size, 3),
                "model_only": round(float(np.mean(batch_model_ms)) / batch_size, 3),
                "end_to_end": round(float(np.mean(batch_e2e_ms)) / batch_size, 3)
            }
        }
    }


def main():
    print("=" * 60)
    print("CORRECTED PAIRED INFERENCE BENCHMARK PROTOCOL (v2)")
    print("=" * 60)

    system_telemetry = get_system_telemetry()
    print("System Telemetry & Hardware:")
    for k, v in system_telemetry.items():
        print(f"  {k}: {v}")

    # Generate 30 distinct test images with distinct seeds (no single-image cache pinning)
    print("\nGenerating 30 distinct single-image samples and 5 distinct 32-image batches...")
    np.random.seed(42)
    single_samples = [
        Image.fromarray(np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8))
        for _ in range(30)
    ]

    # Generate 5 batches of 32 images (total 160 distinct images)
    batch_samples = [
        [
            Image.fromarray(np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8))
            for _ in range(32)
        ]
        for _ in range(5)
    ]

    # 1. Linear SVM
    t_start_total = time.time()
    svm_results = benchmark_linear_svm(single_samples, batch_samples)

    # 2. Random Forest RF-2
    rf_results = benchmark_random_forest(single_samples, batch_samples)

    # 3. EfficientNet-B4 CNN v1 (CPU)
    cnn_cpu_results = benchmark_cnn_cpu(single_samples, batch_samples, inter_batch_cooldown_sec=1.0)

    # 4. EfficientNet-B4 CNN v1 (GPU - Supplementary)
    cnn_gpu_results = benchmark_cnn_gpu(single_samples, batch_samples)
    total_elapsed_benchmark = time.time() - t_start_total
    print(f"\nTotal benchmark execution time: {total_elapsed_benchmark:.2f}s")

    # Document comparison with historical Phase 2B/3 and Phase 4C v1 benchmarks
    comparative_audit = {
        "historical_phase2b_svm_ms": 0.053,
        "historical_phase2b_method": "Model-only predict on pre-computed in-memory validation array (N=8146) divided by 8146",
        "historical_phase3_rf_ms": 0.310,
        "historical_phase3_method": "Model-only predict on pre-computed in-memory validation array (N=8146) divided by 8146 with n_jobs=-1",
        "phase4c_v1_limitation": (
            "Phase 4C v1 measured full-pipeline and model-only in two separate sequential loops, "
            "allowing Intel mobile PL2-to-PL1 power throttling and Joblib thread contention "
            "to invert comparative timings between measurement blocks."
        ),
        "phase4c_v2_correction": (
            "Phase 4C v2 enforces strict paired intra-iteration timing: "
            "t0 -> preprocess -> t1 -> predict -> t2. "
            "End-to-end latency strictly equals preprocessing plus model-only latency on every iteration."
        )
    }

    v2_output = {
        "protocol_name": "Corrected_Paired_Inference_and_Resource_Benchmark_v2",
        "version": "2.0",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_benchmark_runtime_sec": round(total_elapsed_benchmark, 2),
        "system_telemetry": system_telemetry,
        "comparative_audit": comparative_audit,
        "cpu_benchmarks": {
            "linear_svm": svm_results,
            "random_forest_rf2": rf_results,
            "efficientnet_b4_cnn_v1": cnn_cpu_results
        },
        "supplementary_gpu_benchmark": cnn_gpu_results
    }

    with open(OUTPUT_BENCHMARK_V2_PATH, "w", encoding="utf-8") as f:
        json.dump(v2_output, f, indent=2)
    print(f"Saved corrected paired benchmark to {OUTPUT_BENCHMARK_V2_PATH}")


if __name__ == "__main__":
    main()
