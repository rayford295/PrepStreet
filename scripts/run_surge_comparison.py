"""Grouped-CV comparison: does forecast-time surge inundation sampling add signal?

Compares each baseline feature set against the same set augmented with the
per-advisory NHC inundation categories from sample_surge_features.csv."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prepstreet.experiments import LABEL_ORDER, align_features, concat_features, tabular_features
from prepstreet.experiments_v2 import run_grouped_classification


def main() -> int:
    manifest = pd.read_csv("metadata/manifest.csv", dtype=str, keep_default_na=False, encoding="utf-8-sig")
    splits = pd.read_csv("data/reference/spatial_context/spatial_splits.csv", dtype=str, keep_default_na=False)
    environmental = pd.read_csv(
        "data/reference/spatial_context/sample_environmental_features.csv", dtype=str, keep_default_na=False
    )
    hazard = pd.read_csv(
        "data/reference/modeling_features/sample_hazard_features.csv", dtype=str, keep_default_na=False
    )
    surge = pd.read_csv(
        "data/reference/modeling_features/sample_surge_features.csv", dtype=str, keep_default_na=False
    )
    embeddings = pd.read_csv("outputs/features/pre_image_deep_embeddings.csv")

    data = manifest.merge(splits[["sample_id", "spatial_group_id", "split"]], on="sample_id", how="inner")
    data["target_human_damage_perception"] = data["target_human_damage_perception"].where(
        data["target_human_damage_perception"].ne(""),
        data["human_damage_perception"],
    )
    data = data[data["target_human_damage_perception"].isin(LABEL_ORDER)].copy().reset_index(drop=True)
    y = data["target_human_damage_perception"].to_numpy()
    groups = data["spatial_group_id"].to_numpy()

    env_features = align_features(data, tabular_features(environmental, prefix="env"))
    hazard_features = align_features(data, tabular_features(hazard, prefix="hazard"))
    surge_features = align_features(data, tabular_features(surge, prefix="surge"))
    deep_features = align_features(data, embeddings)

    feature_sets = {
        "surge_only": surge_features,
        "hazard_clean": hazard_features,
        "hazard_surge": concat_features(hazard_features, surge_features),
        "environmental_nsi": env_features,
        "env_surge": concat_features(env_features, surge_features),
        "image_deep_env_hazard": concat_features(deep_features, env_features, hazard_features),
        "image_deep_env_hazard_surge": concat_features(
            deep_features, env_features, hazard_features, surge_features
        ),
    }
    metrics, _ = run_grouped_classification(feature_sets, y, groups, n_splits=5, seed=13)
    frame = pd.DataFrame(metrics)
    out = Path("outputs/experiments/surge_comparison")
    out.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out / "surge_comparison_metrics.csv", index=False)
    print(frame[["feature_set", "model", "macro_f1_mean", "macro_f1_std", "oof_macro_f1"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
