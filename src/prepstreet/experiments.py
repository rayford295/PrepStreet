"""Automated baseline experiments for PrepStreet."""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image


LABEL_ORDER = ("mild", "Moderate", "Severe")
SEMANTIC_TARGETS = ("trees", "trash", "building", "water")
EXCLUDED_FEATURE_COLUMNS = {
    "sample_id",
    "lon",
    "lat",
    "human_damage_perception",
    "target_human_damage_perception",
    "score",
}
# Retrospective columns that must never enter forecast-time model inputs.
EXCLUDED_FEATURE_PREFIXES = ("best_track_eval_only_",)


def run_baseline_experiments(
    data_root: str | Path,
    manifest_csv: str | Path = "metadata/manifest.csv",
    splits_csv: str | Path = "data/reference/spatial_context/spatial_splits.csv",
    environmental_csv: str | Path = "data/reference/spatial_context/sample_environmental_features.csv",
    hazard_csv: str | Path = "data/reference/modeling_features/sample_hazard_features.csv",
    output_dir: str | Path | None = None,
    image_feature_cache: str | Path = "outputs/features/pre_image_handcrafted_features.csv",
    seed: int = 13,
    force_image_features: bool = False,
    max_samples: int | None = None,
) -> dict:
    """Run image, environmental, hazard, and multimodal baseline experiments."""

    root = Path(data_root)
    run_dir = Path(output_dir) if output_dir else default_run_dir()
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    splits = pd.read_csv(splits_csv, dtype=str, keep_default_na=False)
    environmental = pd.read_csv(environmental_csv, dtype=str, keep_default_na=False)
    hazard = pd.read_csv(hazard_csv, dtype=str, keep_default_na=False)

    data = manifest.merge(splits[["sample_id", "split"]], on="sample_id", how="inner")
    data["target_human_damage_perception"] = data["target_human_damage_perception"].where(
        data["target_human_damage_perception"].ne(""),
        data["human_damage_perception"],
    )
    if max_samples:
        data = balanced_sample(data, max_samples=max_samples, seed=seed)
    data = data[data["target_human_damage_perception"].isin(LABEL_ORDER)].copy().reset_index(drop=True)

    image_features = extract_or_load_image_features(
        data,
        data_root=root,
        cache_path=Path(image_feature_cache),
        force=force_image_features,
    )
    image_features = align_features(data, image_features)
    env_features = align_features(data, tabular_features(environmental, prefix="env"))
    hazard_features = align_features(data, tabular_features(hazard, prefix="hazard"))

    feature_sets = {
        "image_handcrafted": image_features,
        "environmental_nsi": env_features,
        "hazard": hazard_features,
        "image_environmental": concat_features(image_features, env_features),
        "image_environmental_hazard": concat_features(image_features, env_features, hazard_features),
    }

    split_masks = split_indices(data)
    y = data["target_human_damage_perception"].to_numpy()

    classification_metrics, classification_predictions = run_classification(feature_sets, y, split_masks, seed)
    classification_metrics_path = run_dir / "classification_metrics.csv"
    classification_predictions_path = run_dir / "classification_predictions.csv"
    pd.DataFrame(classification_metrics).to_csv(classification_metrics_path, index=False)
    classification_predictions.to_csv(classification_predictions_path, index=False)

    regression_metrics, regression_predictions = run_semantic_regression(
        {
            "image_handcrafted": image_features,
            "image_environmental": concat_features(image_features, env_features),
        },
        data,
        split_masks,
        seed,
    )
    regression_metrics_path = run_dir / "semantic_regression_metrics.csv"
    regression_predictions_path = run_dir / "semantic_regression_predictions.csv"
    pd.DataFrame(regression_metrics).to_csv(regression_metrics_path, index=False)
    regression_predictions.to_csv(regression_predictions_path, index=False)

    hazard_variation = describe_variation(hazard, excluded=EXCLUDED_FEATURE_COLUMNS)
    hazard_variation_path = run_dir / "hazard_feature_variation.csv"
    hazard_variation.to_csv(hazard_variation_path, index=False)

    summary = build_summary(
        run_dir=run_dir,
        data=data,
        classification_metrics=pd.DataFrame(classification_metrics),
        regression_metrics=pd.DataFrame(regression_metrics),
        hazard_variation=hazard_variation,
        files={
            "classification_metrics": classification_metrics_path,
            "classification_predictions": classification_predictions_path,
            "semantic_regression_metrics": regression_metrics_path,
            "semantic_regression_predictions": regression_predictions_path,
            "hazard_feature_variation": hazard_variation_path,
        },
    )
    summary_path = run_dir / "summary.md"
    summary_path.write_text(summary, encoding="utf-8")

    payload = {
        "run_dir": run_dir.as_posix(),
        "sample_count": int(len(data)),
        "split_counts": {str(key): int(value) for key, value in data["split"].value_counts().items()},
        "target_distribution": {
            label: int(data["target_human_damage_perception"].eq(label).sum()) for label in LABEL_ORDER
        },
        "files": {key: value.as_posix() for key, value in {
            "summary": summary_path,
            "classification_metrics": classification_metrics_path,
            "classification_predictions": classification_predictions_path,
            "semantic_regression_metrics": regression_metrics_path,
            "semantic_regression_predictions": regression_predictions_path,
            "hazard_feature_variation": hazard_variation_path,
        }.items()},
    }
    (run_dir / "run_profile.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def default_run_dir() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path("outputs") / "experiments" / f"baseline_{stamp}"


def balanced_sample(frame: pd.DataFrame, max_samples: int, seed: int) -> pd.DataFrame:
    if len(frame) <= max_samples:
        return frame
    return (
        frame.groupby(["split", "target_human_damage_perception"], group_keys=False)
        .apply(lambda group: group.sample(min(len(group), max(1, math.ceil(max_samples * len(group) / len(frame)))), random_state=seed))
        .head(max_samples)
        .copy()
    )


def extract_or_load_image_features(
    frame: pd.DataFrame,
    data_root: Path,
    cache_path: Path,
    force: bool = False,
) -> pd.DataFrame:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    sample_ids = set(frame["sample_id"])
    if cache_path.exists() and not force:
        cached = pd.read_csv(cache_path)
        if sample_ids.issubset(set(cached["sample_id"])):
            return cached[cached["sample_id"].isin(sample_ids)].copy()

    rows = []
    total = len(frame)
    for index, (_, row) in enumerate(frame.iterrows(), start=1):
        image_path = data_root / row["pre_image"]
        features = image_feature_row(image_path)
        features["sample_id"] = row["sample_id"]
        rows.append(features)
        if index == 1 or index % 100 == 0 or index == total:
            print(f"Extracted image features for {index}/{total} samples")

    features = pd.DataFrame(rows)
    leading = ["sample_id"] + [column for column in features.columns if column != "sample_id"]
    features = features[leading]
    features.to_csv(cache_path, index=False)
    return features


def image_feature_row(path: Path) -> dict:
    with Image.open(path) as image:
        image = image.convert("RGB")
        resized = image.resize((128, 64), Image.Resampling.BILINEAR)
        thumb = image.resize((32, 16), Image.Resampling.BILINEAR).convert("L")

    arr = np.asarray(resized, dtype=np.float32) / 255.0
    gray = arr.mean(axis=2)
    thumb_arr = np.asarray(thumb, dtype=np.float32).reshape(-1) / 255.0

    features: dict[str, float] = {}
    for channel_index, channel_name in enumerate(("r", "g", "b")):
        channel = arr[:, :, channel_index].reshape(-1)
        features.update(summary_stats(channel, f"rgb_{channel_name}"))
        hist, _ = np.histogram(channel, bins=16, range=(0.0, 1.0), density=False)
        hist = hist.astype(np.float32) / max(1, hist.sum())
        for bin_index, value in enumerate(hist):
            features[f"rgb_{channel_name}_hist_{bin_index:02d}"] = float(value)

    features.update(summary_stats(gray.reshape(-1), "gray"))
    gray_hist, _ = np.histogram(gray.reshape(-1), bins=16, range=(0.0, 1.0), density=False)
    gray_hist = gray_hist.astype(np.float32) / max(1, gray_hist.sum())
    for bin_index, value in enumerate(gray_hist):
        features[f"gray_hist_{bin_index:02d}"] = float(value)

    gy, gx = np.gradient(gray)
    gradient = np.hypot(gx, gy).reshape(-1)
    features.update(summary_stats(gradient, "gradient"))

    height, width, _ = arr.shape
    for y_index, y_slice in enumerate(np.array_split(np.arange(height), 4)):
        for x_index, x_slice in enumerate(np.array_split(np.arange(width), 4)):
            block = arr[np.ix_(y_slice, x_slice)]
            for channel_index, channel_name in enumerate(("r", "g", "b")):
                values = block[:, :, channel_index]
                prefix = f"block_{y_index}_{x_index}_{channel_name}"
                features[f"{prefix}_mean"] = float(values.mean())
                features[f"{prefix}_std"] = float(values.std())

    for index, value in enumerate(thumb_arr):
        features[f"thumb_gray_{index:03d}"] = float(value)
    return features


def summary_stats(values: np.ndarray, prefix: str) -> dict[str, float]:
    return {
        f"{prefix}_mean": float(np.mean(values)),
        f"{prefix}_std": float(np.std(values)),
        f"{prefix}_p10": float(np.percentile(values, 10)),
        f"{prefix}_p50": float(np.percentile(values, 50)),
        f"{prefix}_p90": float(np.percentile(values, 90)),
    }


def tabular_features(frame: pd.DataFrame, prefix: str) -> pd.DataFrame:
    data = frame.copy()
    keep = [
        column
        for column in data.columns
        if column not in EXCLUDED_FEATURE_COLUMNS
        and not column.startswith(EXCLUDED_FEATURE_PREFIXES)
    ]
    data = data[["sample_id"] + keep]

    numeric_parts = {}
    categorical_parts = {}
    for column in keep:
        series = data[column]
        numeric = pd.to_numeric(series, errors="coerce")
        non_empty = series.astype(str).str.strip().ne("")
        numeric_coverage = numeric[non_empty].notna().mean() if non_empty.any() else 0.0
        if numeric_coverage >= 0.95:
            numeric_parts[f"{prefix}_{column}"] = numeric
        else:
            categorical_parts[f"{prefix}_{column}"] = series.astype(str).replace("", "missing")

    output = pd.DataFrame({"sample_id": data["sample_id"]})
    if numeric_parts:
        output = pd.concat([output, pd.DataFrame(numeric_parts)], axis=1)
    if categorical_parts:
        categoricals = pd.get_dummies(pd.DataFrame(categorical_parts), dummy_na=False, dtype=np.float32)
        output = pd.concat([output, categoricals], axis=1)

    feature_columns = [column for column in output.columns if column != "sample_id"]
    output = output[["sample_id"] + [column for column in feature_columns if output[column].notna().any()]]
    return output


def align_features(data: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    aligned = data[["sample_id"]].merge(features, on="sample_id", how="left")
    return aligned


def concat_features(*frames: pd.DataFrame) -> pd.DataFrame:
    sample_ids = frames[0][["sample_id"]].copy()
    parts = [frame.drop(columns=["sample_id"]) for frame in frames]
    return pd.concat([sample_ids] + parts, axis=1)


def split_indices(data: pd.DataFrame) -> dict[str, np.ndarray]:
    return {
        split: data.index[data["split"].eq(split)].to_numpy()
        for split in ("train", "val", "test")
    }


def feature_matrix(features: pd.DataFrame) -> np.ndarray:
    matrix = features.drop(columns=["sample_id"]).apply(pd.to_numeric, errors="coerce")
    return matrix.to_numpy(dtype=np.float32)


def run_classification(
    feature_sets: dict[str, pd.DataFrame],
    y: np.ndarray,
    split_masks: dict[str, np.ndarray],
    seed: int,
) -> tuple[list[dict], pd.DataFrame]:
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    metrics = []
    prediction_rows = []
    models = {
        "dummy_most_frequent": make_pipeline(
            SimpleImputer(strategy="constant", fill_value=0),
            DummyClassifier(strategy="most_frequent"),
        ),
        "logistic_balanced": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed),
        ),
        "random_forest_balanced": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=400,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    }

    for feature_set, features in feature_sets.items():
        x = feature_matrix(features)
        train_idx = split_masks["train"]
        for model_name, model in models.items():
            model.fit(x[train_idx], y[train_idx])
            for split in ("val", "test"):
                idx = split_masks[split]
                pred = model.predict(x[idx])
                row = {
                    "task": "severity_classification",
                    "feature_set": feature_set,
                    "model": model_name,
                    "split": split,
                    "n": int(len(idx)),
                    "accuracy": round(float(accuracy_score(y[idx], pred)), 4),
                    "balanced_accuracy": round(float(balanced_accuracy_score(y[idx], pred)), 4),
                    "macro_f1": round(float(f1_score(y[idx], pred, labels=list(LABEL_ORDER), average="macro", zero_division=0)), 4),
                    "weighted_f1": round(float(f1_score(y[idx], pred, labels=list(LABEL_ORDER), average="weighted", zero_division=0)), 4),
                    "confusion_matrix_labels": "|".join(LABEL_ORDER),
                    "confusion_matrix": json.dumps(confusion_matrix(y[idx], pred, labels=list(LABEL_ORDER)).tolist()),
                }
                metrics.append(row)
                for sample_idx, actual, predicted in zip(idx, y[idx], pred):
                    prediction_rows.append(
                        {
                            "task": "severity_classification",
                            "feature_set": feature_set,
                            "model": model_name,
                            "split": split,
                            "sample_id": features.iloc[sample_idx]["sample_id"],
                            "actual": actual,
                            "predicted": predicted,
                        }
                    )
    return metrics, pd.DataFrame(prediction_rows)


def run_semantic_regression(
    feature_sets: dict[str, pd.DataFrame],
    data: pd.DataFrame,
    split_masks: dict[str, np.ndarray],
    seed: int,
) -> tuple[list[dict], pd.DataFrame]:
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    metrics = []
    prediction_rows = []
    models = {
        "dummy_mean": make_pipeline(
            SimpleImputer(strategy="constant", fill_value=0),
            DummyRegressor(strategy="mean"),
        ),
        "ridge": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-2, 3, 12)),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=3,
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    }

    for feature_set, features in feature_sets.items():
        x = feature_matrix(features)
        for target in SEMANTIC_TARGETS:
            y = pd.to_numeric(data[target], errors="coerce").to_numpy(dtype=np.float32)
            valid = ~np.isnan(y)
            train_idx = np.array([idx for idx in split_masks["train"] if valid[idx]])
            for model_name, model in models.items():
                model.fit(x[train_idx], y[train_idx])
                for split in ("val", "test"):
                    idx = np.array([item for item in split_masks[split] if valid[item]])
                    pred = model.predict(x[idx])
                    rmse = math.sqrt(float(mean_squared_error(y[idx], pred)))
                    row = {
                        "task": "semantic_score_regression",
                        "target": target,
                        "feature_set": feature_set,
                        "model": model_name,
                        "split": split,
                        "n": int(len(idx)),
                        "mae": round(float(mean_absolute_error(y[idx], pred)), 4),
                        "rmse": round(rmse, 4),
                        "r2": round(float(r2_score(y[idx], pred)), 4),
                    }
                    metrics.append(row)
                    for sample_idx, actual, predicted in zip(idx, y[idx], pred):
                        prediction_rows.append(
                            {
                                "task": "semantic_score_regression",
                                "target": target,
                                "feature_set": feature_set,
                                "model": model_name,
                                "split": split,
                                "sample_id": features.iloc[sample_idx]["sample_id"],
                                "actual": round(float(actual), 4),
                                "predicted": round(float(predicted), 4),
                            }
                        )
    return metrics, pd.DataFrame(prediction_rows)


def describe_variation(frame: pd.DataFrame, excluded: Iterable[str]) -> pd.DataFrame:
    rows = []
    for column in frame.columns:
        if column in excluded:
            continue
        series = frame[column].replace("", np.nan)
        numeric = pd.to_numeric(series, errors="coerce")
        row = {
            "feature": column,
            "non_null_count": int(series.notna().sum()),
            "unique_count": int(series.nunique(dropna=True)),
            "is_constant": bool(series.nunique(dropna=True) <= 1),
        }
        if numeric.notna().any():
            row.update(
                {
                    "numeric_min": float(numeric.min()),
                    "numeric_max": float(numeric.max()),
                    "numeric_std": float(numeric.std(ddof=0)),
                }
            )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["is_constant", "unique_count", "feature"])


def best_rows(metrics: pd.DataFrame, metric: str, higher_is_better: bool = True) -> pd.DataFrame:
    rows = []
    for keys, group in metrics[metrics["split"].eq("val")].groupby(["feature_set", "task"], dropna=False):
        ordered = group.sort_values(metric, ascending=not higher_is_better)
        best = ordered.iloc[0]
        test = metrics[
            metrics["feature_set"].eq(best["feature_set"])
            & metrics["model"].eq(best["model"])
            & metrics["split"].eq("test")
        ].copy()
        if "target" in best.index and pd.notna(best.get("target", np.nan)):
            test = test[test["target"].eq(best["target"])]
        if not test.empty:
            rows.append(test.iloc[0].to_dict())
    return pd.DataFrame(rows)


def build_summary(
    run_dir: Path,
    data: pd.DataFrame,
    classification_metrics: pd.DataFrame,
    regression_metrics: pd.DataFrame,
    hazard_variation: pd.DataFrame,
    files: dict[str, Path],
) -> str:
    lines = [
        "# PrepStreet Baseline Run",
        "",
        f"Run directory: `{run_dir.as_posix()}`",
        f"Samples: {len(data)}",
        "",
        "## Target Distribution",
        "",
    ]
    for label in LABEL_ORDER:
        lines.append(f"- `{label}`: {int(data['target_human_damage_perception'].eq(label).sum())}")

    lines.extend(["", "## Classification", ""])
    val_best = (
        classification_metrics[classification_metrics["split"].eq("val")]
        .sort_values(["feature_set", "macro_f1"], ascending=[True, False])
        .groupby("feature_set")
        .head(1)
    )
    for _, row in val_best.iterrows():
        test_row = classification_metrics[
            classification_metrics["feature_set"].eq(row["feature_set"])
            & classification_metrics["model"].eq(row["model"])
            & classification_metrics["split"].eq("test")
        ].iloc[0]
        lines.append(
            f"- `{row['feature_set']}` best val model `{row['model']}`: "
            f"val macro-F1 {row['macro_f1']}, test macro-F1 {test_row['macro_f1']}, "
            f"test balanced accuracy {test_row['balanced_accuracy']}"
        )

    constant_hazard = int(hazard_variation["is_constant"].sum())
    total_hazard = int(len(hazard_variation))
    lines.extend(
        [
            "",
            "## Hazard Feature Variation",
            "",
            f"- Constant hazard columns: {constant_hazard}/{total_hazard}",
            "- Interpret hazard-only baselines as a single-event/global-condition check when most columns are constant.",
        ]
    )

    non_constant = hazard_variation[~hazard_variation["is_constant"]].head(10)
    if not non_constant.empty:
        lines.append("- First non-constant hazard columns: " + ", ".join(non_constant["feature"].astype(str)))

    lines.extend(["", "## Semantic Regression", ""])
    regression_val = regression_metrics[regression_metrics["split"].eq("val")]
    for (feature_set, target), group in regression_val.groupby(["feature_set", "target"]):
        best = group.sort_values("mae").iloc[0]
        test_row = regression_metrics[
            regression_metrics["feature_set"].eq(feature_set)
            & regression_metrics["target"].eq(target)
            & regression_metrics["model"].eq(best["model"])
            & regression_metrics["split"].eq("test")
        ].iloc[0]
        lines.append(
            f"- `{feature_set}` `{target}` best val model `{best['model']}`: "
            f"val MAE {best['mae']}, test MAE {test_row['mae']}, test R2 {test_row['r2']}"
        )

    lines.extend(["", "## Files", ""])
    for label, path in files.items():
        lines.append(f"- `{label}`: `{path.as_posix()}`")
    lines.append("")
    return "\n".join(lines)
