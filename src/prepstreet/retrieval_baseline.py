"""Retrieval baseline: predict post-disaster outcome by nearest pre-disaster neighbor.

For each sample, retrieve the most similar training-fold pre-disaster scene
(cosine similarity over frozen embeddings) and use its observed post-disaster
image, severity label, and semantic scores as the prediction. This is the
no-learning reference that any generative model must beat."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .experiments import LABEL_ORDER, SEMANTIC_TARGETS

SEVERITY_SCORE = {"mild": 0.0, "Moderate": 1.0, "Severe": 2.0}


def run_retrieval_baseline(
    manifest_csv: str | Path = "metadata/manifest.csv",
    splits_csv: str | Path = "data/reference/spatial_context/spatial_splits.csv",
    pre_embedding_cache: str | Path = "outputs/features/pre_image_deep_embeddings.csv",
    output_dir: str | Path = "outputs/experiments/retrieval_baseline",
    n_splits: int = 5,
    n_neighbors: int = 3,
) -> dict:
    from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error
    from sklearn.model_selection import GroupKFold

    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    splits = pd.read_csv(splits_csv, dtype=str, keep_default_na=False)
    embeddings = pd.read_csv(pre_embedding_cache)

    data = manifest.merge(splits[["sample_id", "spatial_group_id"]], on="sample_id", how="inner")
    data["target_human_damage_perception"] = data["target_human_damage_perception"].where(
        data["target_human_damage_perception"].ne(""),
        data["human_damage_perception"],
    )
    data = data[data["target_human_damage_perception"].isin(LABEL_ORDER)].copy().reset_index(drop=True)

    matrix = (
        data[["sample_id"]]
        .merge(embeddings, on="sample_id", how="left")
        .drop(columns=["sample_id"])
        .to_numpy(dtype=np.float32)
    )
    matrix = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-8)
    y = data["target_human_damage_perception"].to_numpy()
    groups = data["spatial_group_id"].to_numpy()
    scores = {
        target: pd.to_numeric(data[target], errors="coerce").to_numpy(dtype=np.float64)
        for target in SEMANTIC_TARGETS
    }

    predicted = np.empty(len(y), dtype=object)
    predicted_scores = {target: np.full(len(y), np.nan) for target in SEMANTIC_TARGETS}
    neighbor_ids = np.empty(len(y), dtype=object)
    neighbor_similarity = np.zeros(len(y))

    splitter = GroupKFold(n_splits=n_splits)
    for train_idx, test_idx in splitter.split(matrix, y, groups):
        similarity = matrix[test_idx] @ matrix[train_idx].T
        top = np.argsort(-similarity, axis=1)[:, :n_neighbors]
        for row, test_pos in enumerate(test_idx):
            neighbors = train_idx[top[row]]
            labels, counts = np.unique(y[neighbors], return_counts=True)
            predicted[test_pos] = labels[np.argmax(counts)]
            neighbor_ids[test_pos] = data.iloc[neighbors[0]]["sample_id"]
            neighbor_similarity[test_pos] = float(similarity[row, top[row][0]])
            for target in SEMANTIC_TARGETS:
                predicted_scores[target][test_pos] = float(np.nanmean(scores[target][neighbors]))

    predicted = predicted.astype(str)
    metrics = {
        "task": "retrieval_baseline",
        "n_neighbors": n_neighbors,
        "protocol": f"group_kfold_{n_splits}",
        "severity_macro_f1": round(
            float(f1_score(y, predicted, labels=list(LABEL_ORDER), average="macro", zero_division=0)), 4
        ),
        "severity_balanced_accuracy": round(float(balanced_accuracy_score(y, predicted)), 4),
        **{
            f"oof_f1_{label}": round(float(score), 4)
            for label, score in zip(
                LABEL_ORDER,
                f1_score(y, predicted, labels=list(LABEL_ORDER), average=None, zero_division=0),
            )
        },
    }
    for target in SEMANTIC_TARGETS:
        valid = ~np.isnan(scores[target]) & ~np.isnan(predicted_scores[target])
        metrics[f"semantic_mae_{target}"] = round(
            float(mean_absolute_error(scores[target][valid], predicted_scores[target][valid])), 4
        )

    predictions = pd.DataFrame(
        {
            "sample_id": data["sample_id"],
            "actual": y,
            "predicted": predicted,
            "retrieved_neighbor": neighbor_ids.astype(str),
            "neighbor_cosine_similarity": np.round(neighbor_similarity, 4),
        }
    )
    predictions.to_csv(run_dir / "retrieval_predictions.csv", index=False)
    (run_dir / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics
