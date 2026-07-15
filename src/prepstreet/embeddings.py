"""Frozen deep image embeddings for PrepStreet baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_BACKBONE = "dinov2_vitb14"
FALLBACK_BACKBONE = "resnet50"
# Panoramas are 1024x512; keep the 2:1 aspect and stay divisible by 14 for ViT patching.
DINOV2_INPUT_SIZE = (224, 448)
RESNET_INPUT_SIZE = (256, 512)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def extract_image_embeddings(
    manifest_csv: str | Path,
    data_root: str | Path,
    image_column: str,
    cache_path: str | Path,
    backbone: str = DEFAULT_BACKBONE,
    batch_size: int = 32,
    force: bool = False,
) -> pd.DataFrame:
    """Extract frozen embeddings for one image column of the manifest, with CSV cache."""

    import torch

    manifest = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    cache = Path(cache_path)
    cache.parent.mkdir(parents=True, exist_ok=True)

    sample_ids = manifest["sample_id"].tolist()
    if cache.exists() and not force:
        cached = pd.read_csv(cache, dtype={"sample_id": str})
        if set(sample_ids).issubset(set(cached["sample_id"])):
            return cached[cached["sample_id"].isin(set(sample_ids))].copy()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, input_size, embed_fn = load_backbone(backbone, device)

    root = Path(data_root)
    rows: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(manifest), batch_size):
            chunk = manifest.iloc[start : start + batch_size]
            batch = torch.stack(
                [load_image_tensor(root / rel_path, input_size) for rel_path in chunk[image_column]]
            ).to(device)
            rows.append(embed_fn(model, batch).float().cpu().numpy())
            done = min(start + batch_size, len(manifest))
            if start == 0 or done % (batch_size * 10) < batch_size or done == len(manifest):
                print(f"Embedded {done}/{len(manifest)} images ({image_column}, {backbone})")

    matrix = np.concatenate(rows, axis=0)
    frame = pd.DataFrame(matrix, columns=[f"emb_{i:04d}" for i in range(matrix.shape[1])])
    frame.insert(0, "sample_id", sample_ids)
    frame.to_csv(cache, index=False)
    return frame


def load_backbone(backbone: str, device):
    import torch

    if backbone == "dinov2_vitb14":
        try:
            model = torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14", verbose=False)
            model.eval().to(device)
            return model, DINOV2_INPUT_SIZE, dinov2_embed
        except Exception as error:  # noqa: BLE001 - fall back to a local torchvision backbone
            print(f"DINOv2 unavailable ({error}); falling back to {FALLBACK_BACKBONE}")
            backbone = FALLBACK_BACKBONE

    if backbone == "resnet50":
        from torchvision.models import ResNet50_Weights, resnet50

        model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = torch.nn.Identity()
        model.eval().to(device)
        return model, RESNET_INPUT_SIZE, resnet_embed

    raise ValueError(f"Unsupported backbone: {backbone}")


def dinov2_embed(model, batch):
    output = model.forward_features(batch)
    cls_token = output["x_norm_clstoken"]
    patch_mean = output["x_norm_patchtokens"].mean(dim=1)
    import torch

    return torch.cat([cls_token, patch_mean], dim=1)


def resnet_embed(model, batch):
    return model(batch)


def load_image_tensor(path: Path, input_size: tuple[int, int]):
    import torch
    from PIL import Image

    with Image.open(path) as image:
        image = image.convert("RGB").resize((input_size[1], input_size[0]), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    array = (array - np.asarray(IMAGENET_MEAN, dtype=np.float32)) / np.asarray(IMAGENET_STD, dtype=np.float32)
    return torch.from_numpy(array.transpose(2, 0, 1))
