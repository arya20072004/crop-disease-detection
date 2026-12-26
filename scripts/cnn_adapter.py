"""
cnn_adapter.py
==============
CCA 1 Pattern Recognition CNN Inference Adapter.

Encapsulates CropDiseaseClassifier (EfficientNet-B4) for evaluation:
- Loads CNN v1 (primary zero-shot field benchmark model, archive/increment_1_cnn/best_model.pth).
- Loads CNN v2 (domain-adapted reference with PlantDoc exposure, models/weights/best_model_v2.pth).
- Uses exact 380x380 resolution and ImageNet normalisation.
- Provides batch inference (logits, probabilities, predicted indices and class names).
- Provides access to the 512-dimensional embedding layer for pattern recognition comparison.
- Instantiates without downloading ImageNet weights (weights=None).
- Does not modify production API or checkpoint files.
"""

import sys
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union, Any

# Ensure site-packages fallback if required
for p in [
    r"C:\Users\aryab\Coding\CV\myenv\Lib\site-packages",
    r"C:\Users\aryab\Coding\AI_Model_Registry\.venv\Lib\site-packages"
]:
    if Path(p).exists() and p not in sys.path:
        sys.path.insert(0, p)

import torch
import torch.nn as nn
from torchvision.models import efficientnet_b4
import numpy as np
from PIL import Image
import cv2

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_CLASS_NAMES = REPO_ROOT / "models" / "configs" / "class_names.json"
CHECKPOINT_V1 = REPO_ROOT / "archive" / "increment_1_cnn" / "best_model.pth"
CHECKPOINT_V2 = REPO_ROOT / "models" / "weights" / "best_model_v2.pth"

IMG_SIZE = 380
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class CropDiseaseClassifier(nn.Module):
    """
    EfficientNet-B4 Crop Disease Classifier matching increment 1 architecture.
    Instantiated with weights=None to prevent downloading ImageNet weights.
    """
    def __init__(self, num_classes: int = 38, dropout: float = 0.4):
        super().__init__()
        backbone = efficientnet_b4(weights=None)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.embedding = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(1792, 512),
            nn.ReLU()
        )
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(self.embedding(x))

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts the 512-dimensional embedding vector (eval mode deactivates dropout)."""
        with torch.no_grad():
            x = self.features(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            return self.embedding(x)


def preprocess_image(
    image_input: Union[str, Path, np.ndarray, Image.Image],
    target_size: int = IMG_SIZE
) -> np.ndarray:
    """
    Preprocesses an input image to (target_size, target_size, 3) normalized by ImageNet statistics.
    Returns float32 numpy array with values in normalized space, shape (3, target_size, target_size).
    """
    if isinstance(image_input, (str, Path)):
        p = Path(image_input)
        if not p.exists():
            raise FileNotFoundError(f"Image not found at {p}")
        with Image.open(p) as pil_img:
            img_rgb = np.array(pil_img.convert("RGB"), dtype=np.uint8)
    elif isinstance(image_input, Image.Image):
        img_rgb = np.array(image_input.convert("RGB"), dtype=np.uint8)
    elif isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        elif image_input.ndim == 3 and image_input.shape[2] == 4:
            img_rgb = cv2.cvtColor(image_input, cv2.COLOR_RGBA2RGB)
        else:
            img_rgb = image_input.copy()
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")

    # Deterministic resize
    resized = cv2.resize(img_rgb, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

    # Scale to [0, 1]
    norm_img = resized.astype(np.float32) / 255.0

    # Normalize by ImageNet mean and std
    norm_img = (norm_img - IMAGENET_MEAN) / IMAGENET_STD

    # Transpose to Channel-First (C, H, W)
    chw = np.transpose(norm_img, (2, 0, 1)).astype(np.float32)
    return chw


class CNNAdapter:
    """
    Inference adapter for CropDiseaseClassifier.
    Supports both CNN v1 and CNN v2 with evaluation metadata and batch execution.
    """
    def __init__(
        self,
        checkpoint_path: Union[str, Path],
        version: str = "v1",
        device: Optional[Union[str, torch.device]] = None
    ):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at {self.checkpoint_path}")

        self.version = version.lower()
        if self.version == "v1":
            self.model_role = "CNN v1 (Zero-Shot Field Benchmark)"
            self.description = "Trained strictly on PlantVillage (v1). True zero-shot field benchmark with no PlantDoc exposure."
            self.has_plantdoc_leakage = False
        elif self.version == "v2":
            self.model_role = "CNN v2 (Domain-Adapted Reference)"
            self.description = "Domain-adapted on combined PlantVillage and PlantDoc (all splits). Evaluated as reference with test set exposure."
            self.has_plantdoc_leakage = True
        else:
            self.model_role = f"CNN Custom ({version})"
            self.description = f"Model loaded from {self.checkpoint_path.name}"
            self.has_plantdoc_leakage = None

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

        # Load class names
        with open(CONFIG_CLASS_NAMES, "r", encoding="utf-8") as f:
            self.class_names: List[str] = json.load(f)
        self.num_classes = len(self.class_names)

        # Initialize model without downloading pretrained weights
        self.model = CropDiseaseClassifier(num_classes=self.num_classes)

        # Load weights safely
        state_dict = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        # Freeze all parameters
        for p in self.model.parameters():
            p.requires_grad = False

    @classmethod
    def load_v1(cls, device: Optional[Union[str, torch.device]] = None) -> "CNNAdapter":
        """Factory method to load the official CNN v1 zero-shot benchmark checkpoint."""
        return cls(checkpoint_path=CHECKPOINT_V1, version="v1", device=device)

    @classmethod
    def load_v2(cls, device: Optional[Union[str, torch.device]] = None) -> "CNNAdapter":
        """Factory method to load the official CNN v2 domain-adapted reference checkpoint."""
        return cls(checkpoint_path=CHECKPOINT_V2, version="v2", device=device)

    def predict_batch(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        batch_size: int = 32
    ) -> Dict[str, Any]:
        """
        Runs batch prediction over a list of images or image paths.
        Returns:
            logits: (N, 38) numpy array
            probabilities: (N, 38) numpy array
            predicted_indices: (N,) numpy array
            predicted_classes: List[str]
            top5: List of top-5 (class, conf) tuples per image
        """
        if len(images) == 0:
            return {
                "logits": np.empty((0, self.num_classes), dtype=np.float32),
                "probabilities": np.empty((0, self.num_classes), dtype=np.float32),
                "predicted_indices": np.empty((0,), dtype=np.int64),
                "predicted_classes": [],
                "top5": []
            }

        all_logits = []
        all_probs = []

        # Batch iteration
        for i in range(0, len(images), batch_size):
            batch_slice = images[i : i + batch_size]
            tensors = [preprocess_image(img) for img in batch_slice]
            batch_tensor = torch.tensor(np.stack(tensors), dtype=torch.float32, device=self.device)

            with torch.no_grad():
                logits = self.model(batch_tensor)
                probs = torch.softmax(logits, dim=1)

            all_logits.append(logits.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

        cat_logits = np.concatenate(all_logits, axis=0)
        cat_probs = np.concatenate(all_probs, axis=0)
        pred_indices = np.argmax(cat_probs, axis=1)
        pred_classes = [self.class_names[idx] for idx in pred_indices]

        # Top 5 list
        top5_list = []
        for row in cat_probs:
            top_idxs = np.argsort(row)[::-1][:5]
            top5_list.append([{"class": self.class_names[j], "prob": float(row[j])} for j in top_idxs])

        return {
            "logits": cat_logits,
            "probabilities": cat_probs,
            "predicted_indices": pred_indices,
            "predicted_classes": pred_classes,
            "top5": top5_list
        }

    def predict_single(
        self,
        image: Union[str, Path, np.ndarray, Image.Image]
    ) -> Dict[str, Any]:
        """Runs single-image inference."""
        res = self.predict_batch([image], batch_size=1)
        return {
            "predicted_class": res["predicted_classes"][0],
            "predicted_index": int(res["predicted_indices"][0]),
            "confidence": float(res["probabilities"][0][res["predicted_indices"][0]]),
            "probabilities": res["probabilities"][0],
            "top5": res["top5"][0]
        }

    def get_embeddings(
        self,
        images: List[Union[str, Path, np.ndarray, Image.Image]],
        batch_size: int = 32
    ) -> np.ndarray:
        """
        Extracts 512-dimensional embeddings for a list of images.
        Returns: (N, 512) float32 numpy array.
        """
        if len(images) == 0:
            return np.empty((0, 512), dtype=np.float32)

        all_embs = []
        for i in range(0, len(images), batch_size):
            batch_slice = images[i : i + batch_size]
            tensors = [preprocess_image(img) for img in batch_slice]
            batch_tensor = torch.tensor(np.stack(tensors), dtype=torch.float32, device=self.device)

            with torch.no_grad():
                embs = self.model.get_embedding(batch_tensor)

            all_embs.append(embs.cpu().numpy())

        return np.concatenate(all_embs, axis=0)


if __name__ == "__main__":
    print("Testing CNN Adapter loading...")
    v1 = CNNAdapter.load_v1(device="cpu")
    print(f"Loaded {v1.model_role} OK")
    v2 = CNNAdapter.load_v2(device="cpu")
    print(f"Loaded {v2.model_role} OK")

    dummy_img = np.random.randint(0, 256, (380, 380, 3), dtype=np.uint8)
    res1 = v1.predict_single(dummy_img)
    emb1 = v1.get_embeddings([dummy_img])
    print(f"v1 Pred: {res1['predicted_class']} (conf: {res1['confidence']:.2%}), emb shape: {emb1.shape}")
    assert emb1.shape == (1, 512)
    print("CNNAdapter self-test PASSED.")

