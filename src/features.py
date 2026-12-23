"""Pretrained MobileNetV3 image embeddings shared by Members 1-3."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_TRANSFORM = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ]
)
_MODEL: nn.Module | None = None


def get_embedding_model() -> nn.Module:
    """Load ImageNet-pretrained MobileNetV3-Small as a feature extractor."""
    global _MODEL
    if _MODEL is None:
        weights = MobileNet_V3_Small_Weights.DEFAULT
        model = mobilenet_v3_small(weights=weights)
        model.classifier = nn.Identity()
        model.eval().to(DEVICE)
        _MODEL = model
    return _MODEL


@torch.inference_mode()
def extract_embeddings(
    images: Iterable[Image.Image], batch_size: int = 64
) -> np.ndarray:
    """Convert PIL images to 576-dimensional MobileNetV3 embeddings."""
    model = get_embedding_model()
    image_list = list(images)
    batches: list[np.ndarray] = []
    for start in range(0, len(image_list), batch_size):
        batch = torch.stack(
            [_TRANSFORM(image.convert("RGB")) for image in image_list[start : start + batch_size]]
        ).to(DEVICE)
        embeddings = model(batch).detach().cpu().numpy().astype(np.float32)
        batches.append(embeddings)
    return np.vstack(batches) if batches else np.empty((0, 576), dtype=np.float32)


def extract_path_embeddings(
    paths: Iterable[str | Path], batch_size: int = 64
) -> np.ndarray:
    """Extract embeddings from image paths in batches."""
    path_list = [Path(path) for path in paths]
    all_embeddings: list[np.ndarray] = []
    for start in range(0, len(path_list), batch_size):
        images: list[Image.Image] = []
        for path in path_list[start : start + batch_size]:
            with Image.open(path) as image:
                images.append(image.convert("RGB").copy())
        all_embeddings.append(extract_embeddings(images, batch_size=batch_size))
        print(f"Embedded {min(start + batch_size, len(path_list))}/{len(path_list)} images")
    return np.vstack(all_embeddings)
