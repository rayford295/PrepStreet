"""End-to-end CNN probe for generation evaluation.

Fine-tunes a ResNet-50 severity classifier on real post-disaster imagery
(train split), selects the epoch on the val split, then evaluates the frozen
classifier on real post-disaster test images and on the candidate images for
the same test samples (generated scenarios, copied pre-images, retrieval
neighbors). The real-vs-generated gap quantifies how much sample-specific
damage signal survives generation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .experiments import LABEL_ORDER
from .generation import TRAIN_SIZE, load_pairs

LABEL_TO_INDEX = {label: index for index, label in enumerate(LABEL_ORDER)}


class ImageLabelDataset:
    """Module-level dataset so Windows spawn workers can pickle it."""

    def __init__(self, paths: list[Path], labels: list[int], train: bool):
        self.paths = paths
        self.labels = labels
        self.train = train

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        import torch
        from PIL import Image

        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB").resize(
                (TRAIN_SIZE[1], TRAIN_SIZE[0]), Image.Resampling.BILINEAR
            )
            if self.train and np.random.rand() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = (array - np.asarray([0.485, 0.456, 0.406], dtype=np.float32)) / np.asarray(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        return torch.from_numpy(array.transpose(2, 0, 1)), self.labels[index]


def run_classifier_probe(
    data_root: str | Path,
    generated_dir: str | Path,
    manifest_csv: str | Path = "metadata/manifest.csv",
    splits_csv: str | Path = "data/reference/spatial_context/spatial_splits.csv",
    retrieval_predictions_csv: str | Path = "outputs/experiments/retrieval_baseline/retrieval_predictions.csv",
    output_dir: str | Path = "outputs/generation/ip2p_milton/cnn_probe",
    epochs: int = 8,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    seed: int = 13,
) -> dict:
    import torch
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
    )
    from torch.utils.data import DataLoader
    from torchvision.models import ResNet50_Weights, resnet50

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = Path(data_root)

    data = load_pairs(manifest_csv, splits_csv)
    frames = {split: data[data["split"].eq(split)].reset_index(drop=True) for split in ("train", "val", "test")}

    def post_dataset(frame: pd.DataFrame, train: bool) -> ImageLabelDataset:
        return ImageLabelDataset(
            [root / rel for rel in frame["post_image"]],
            [LABEL_TO_INDEX[label] for label in frame["target_human_damage_perception"]],
            train=train,
        )

    train_loader = DataLoader(
        post_dataset(frames["train"], train=True),
        batch_size=batch_size, shuffle=True, num_workers=2, drop_last=True, pin_memory=True,
    )

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Linear(model.fc.in_features, len(LABEL_ORDER))
    model = model.to(device)

    counts = np.bincount([LABEL_TO_INDEX[l] for l in frames["train"]["target_human_damage_perception"]])
    class_weights = torch.tensor((counts.sum() / (len(counts) * counts)), dtype=torch.float32, device=device)
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()

    def evaluate_paths(paths: list[Path], labels: np.ndarray) -> dict:
        loader = DataLoader(
            ImageLabelDataset(paths, list(labels), train=False),
            batch_size=batch_size * 2, shuffle=False, num_workers=2, pin_memory=True,
        )
        model.eval()
        predictions = []
        with torch.inference_mode(), torch.cuda.amp.autocast():
            for images, _ in loader:
                logits = model(images.to(device, non_blocking=True))
                predictions.append(logits.argmax(dim=1).cpu().numpy())
        pred = np.concatenate(predictions)
        return {
            "accuracy": round(float(accuracy_score(labels, pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(labels, pred)), 4),
            "macro_f1": round(float(f1_score(labels, pred, average="macro", zero_division=0)), 4),
            "per_class_f1": [
                round(float(v), 4) for v in f1_score(labels, pred, average=None, zero_division=0)
            ],
            "confusion_matrix": confusion_matrix(labels, pred, labels=list(range(len(LABEL_ORDER)))).tolist(),
        }

    val_labels = np.array([LABEL_TO_INDEX[l] for l in frames["val"]["target_human_damage_perception"]])
    val_paths = [root / rel for rel in frames["val"]["post_image"]]

    best_val, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_losses = []
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.cuda.amp.autocast():
                loss = criterion(model(images), labels)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            epoch_losses.append(float(loss))
        val_metrics = evaluate_paths(val_paths, val_labels)
        print(
            f"epoch {epoch}/{epochs} loss {np.mean(epoch_losses):.4f} "
            f"val macro-F1 {val_metrics['macro_f1']:.4f}",
            flush=True,
        )
        if val_metrics["macro_f1"] > best_val:
            best_val = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    test = frames["test"]
    test_labels = np.array([LABEL_TO_INDEX[l] for l in test["target_human_damage_perception"]])
    retrieval = pd.read_csv(retrieval_predictions_csv, dtype=str)
    retrieval_map = retrieval.set_index("sample_id")["retrieved_neighbor"].to_dict()
    neighbor_post = data.set_index("sample_id")["post_image"]
    generated_root = Path(generated_dir)

    candidates = {
        "real_post_test": [root / rel for rel in test["post_image"]],
        "generated_test": [generated_root / f"{sid}.png" for sid in test["sample_id"]],
        "copy_pre_test": [root / rel for rel in test["pre_image"]],
        "retrieval_post_test": [root / neighbor_post[retrieval_map[sid]] for sid in test["sample_id"]],
    }
    results = {
        "probe": "resnet50_finetuned_on_real_post_train",
        "epochs": epochs,
        "best_val_macro_f1": round(float(best_val), 4),
        "label_order": list(LABEL_ORDER),
        "n_test": int(len(test)),
    }
    for name, paths in candidates.items():
        results[name] = evaluate_paths(paths, test_labels)
        print(f"{name}: macro-F1 {results[name]['macro_f1']}", flush=True)

    (out_dir / "cnn_probe_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    torch.save(best_state, out_dir / "resnet50_severity_probe.pt")
    return results
