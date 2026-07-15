#!/usr/bin/env python
"""Ian non-street full-stack validation.

This is the Ian counterpart to the PrepStreet tabular/overhead stack, with
pre-street imagery intentionally deferred. It evaluates hazard, environmental
/ NSI, AlphaEarth, and their combinations on the repaired CVIAN spatial split.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from prepstreet.experiments import align_features, concat_features, feature_matrix, tabular_features  # noqa: E402


CLASS_ORDER = ("mild", "Moderate", "Severe")
LABEL_MAP = {
    "0": "mild",
    "1": "Moderate",
    "2": "Severe",
    "0_MinorDamage": "mild",
    "1_ModerateDamage": "Moderate",
    "2_SevereDamage": "Severe",
}
SPLIT_NAMES = ("train", "val", "test")


def _relative_text(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _read_split(split_dir: Path, split: str) -> pd.DataFrame:
    path = split_dir / f"{split}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(
        path,
        dtype={
            "sample_id": str,
            "mapillary_id": str,
            "objectid": str,
            "group_id": str,
            "sequence_id": str,
            "spatial_block_id": str,
            "tile_id": str,
        },
    )
    frame = frame.copy()
    frame["split"] = split
    frame["target"] = frame["label"].astype(str).map(LABEL_MAP)
    if frame["target"].isna().any():
        missing = sorted(frame.loc[frame["target"].isna(), "label"].astype(str).unique())
        raise ValueError(f"Unmapped Ian labels: {missing}")
    return frame


def load_ian_data(split_dir: Path) -> pd.DataFrame:
    data = pd.concat([_read_split(split_dir, split) for split in SPLIT_NAMES], ignore_index=True)
    if data["sample_id"].duplicated().any():
        dupes = data.loc[data["sample_id"].duplicated(), "sample_id"].head().tolist()
        raise ValueError(f"Sample IDs are not unique across splits: {dupes}")
    return data.sort_values("sample_id").reset_index(drop=True)


def classification_models(seed: int) -> dict[str, Any]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "logistic_balanced": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed),
        ),
        "random_forest_balanced": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    }


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

    per_class = f1_score(y_true, y_pred, labels=list(CLASS_ORDER), average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(CLASS_ORDER), average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=list(CLASS_ORDER), average="weighted", zero_division=0)),
        **{f"f1_{name}": float(per_class[index]) for index, name in enumerate(CLASS_ORDER)},
        "confusion_matrix": json.dumps(
            confusion_matrix(y_true, y_pred, labels=list(CLASS_ORDER)).tolist(),
            separators=(",", ":"),
        ),
    }


def _prefixed_features(path: Path, prefix: str, data: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    return align_features(data, tabular_features(raw, prefix=prefix))


def build_feature_sets(
    *,
    data: pd.DataFrame,
    environmental_csv: Path,
    hazard_csv: Path,
    alphaearth_csv: Path,
) -> dict[str, pd.DataFrame]:
    env = _prefixed_features(environmental_csv, "env", data)
    hazard = _prefixed_features(hazard_csv, "hazard", data)
    alphaearth = _prefixed_features(alphaearth_csv, "ae", data)
    return {
        "hazard_clean": hazard,
        "environmental_nsi": env,
        "alphaearth_overhead": alphaearth,
        "env_hazard": concat_features(env, hazard),
        "hazard_alphaearth": concat_features(hazard, alphaearth),
        "environmental_alphaearth": concat_features(env, alphaearth),
        "env_hazard_alphaearth": concat_features(env, hazard, alphaearth),
    }


def run_validation(
    *,
    split_dir: Path,
    environmental_csv: Path,
    hazard_csv: Path,
    alphaearth_csv: Path,
    output_dir: Path,
    seed: int,
) -> dict[str, Any]:
    data = load_ian_data(split_dir)
    feature_sets = build_feature_sets(
        data=data,
        environmental_csv=environmental_csv,
        hazard_csv=hazard_csv,
        alphaearth_csv=alphaearth_csv,
    )
    split_indices = {split: data.index[data["split"].eq(split)].to_numpy() for split in SPLIT_NAMES}
    y = data["target"].to_numpy()

    metrics_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    feature_inventory: list[dict[str, Any]] = []

    for feature_set, features in feature_sets.items():
        x = feature_matrix(features)
        feature_inventory.append(
            {
                "feature_set": feature_set,
                "n_feature_columns": int(x.shape[1]),
                "missing_all_rows": int(pd.DataFrame(x).isna().all(axis=1).sum()),
            }
        )
        for model_name, model in classification_models(seed).items():
            train_idx = split_indices["train"]
            model.fit(x[train_idx], y[train_idx])
            for split in SPLIT_NAMES:
                idx = split_indices[split]
                y_true = y[idx]
                y_pred = model.predict(x[idx])
                row = {
                    "feature_set": feature_set,
                    "model": model_name,
                    "fit_split": "train",
                    "eval_split": split,
                    "n_samples": int(len(idx)),
                    "n_spatial_blocks": int(data.iloc[idx]["spatial_block_id"].nunique()),
                }
                row.update(_metrics(y_true, y_pred))
                metrics_rows.append(row)

                probs = model.predict_proba(x[idx])
                class_order = list(model.classes_)
                preds = data.iloc[idx][
                    [
                        "sample_id",
                        "split",
                        "label",
                        "label_name",
                        "target",
                        "spatial_block_id",
                        "tile_id",
                        "sequence_id",
                        "mapillary_id",
                    ]
                ].copy()
                preds.insert(1, "feature_set", feature_set)
                preds.insert(2, "model", model_name)
                preds["prediction"] = y_pred
                for label in CLASS_ORDER:
                    preds[f"prob_{label}"] = probs[:, class_order.index(label)] if label in class_order else 0.0
                prediction_frames.append(preds)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metrics_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    inventory = pd.DataFrame(feature_inventory)
    selected = select_by_validation(metrics)

    metrics_path = output_dir / "metrics.csv"
    predictions_path = output_dir / "predictions.csv"
    inventory_path = output_dir / "feature_inventory.csv"
    selected_path = output_dir / "val_selected_test_metrics.csv"
    summary_path = output_dir / "summary.md"
    profile_path = output_dir / "run_profile.json"
    metrics.to_csv(metrics_path, index=False)
    predictions.to_csv(predictions_path, index=False)
    inventory.to_csv(inventory_path, index=False)
    selected.to_csv(selected_path, index=False)
    summary_path.write_text(build_summary(metrics, selected, inventory), encoding="utf-8")

    payload = {
        "schema_version": "ian-nonstreet-stack-validation-v1",
        "split_dir": _relative_text(split_dir),
        "environmental_csv": _relative_text(environmental_csv),
        "hazard_csv": _relative_text(hazard_csv),
        "alphaearth_csv": _relative_text(alphaearth_csv),
        "output_dir": _relative_text(output_dir),
        "seed": int(seed),
        "n_samples": int(len(data)),
        "split_counts": {split: int(data["split"].eq(split).sum()) for split in SPLIT_NAMES},
        "class_order": list(CLASS_ORDER),
        "files": {
            "metrics": _relative_text(metrics_path),
            "predictions": _relative_text(predictions_path),
            "feature_inventory": _relative_text(inventory_path),
            "val_selected_test_metrics": _relative_text(selected_path),
            "summary": _relative_text(summary_path),
        },
    }
    profile_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def select_by_validation(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature_set, group in metrics.groupby("feature_set"):
        validation = group[group["eval_split"].eq("val")].sort_values(
            ["macro_f1", "balanced_accuracy"],
            ascending=False,
        )
        best = validation.iloc[0]
        test = group[
            group["eval_split"].eq("test")
            & group["model"].eq(best["model"])
        ].iloc[0]
        row = test.to_dict()
        row["selection_split"] = "val"
        row["selection_macro_f1"] = float(best["macro_f1"])
        rows.append(row)
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False)


def build_summary(metrics: pd.DataFrame, selected: pd.DataFrame, inventory: pd.DataFrame) -> str:
    lines = [
        "# Ian Non-Street Stack Validation",
        "",
        "Protocol: train on `train`, use `val` for LR/RF model selection, report held-out `test`.",
        "Pre-street imagery is intentionally deferred.",
        "",
        "Existing post-disaster image baselines from the repaired spatial protocol:",
        "",
        "| Input mode | Macro-F1 |",
        "| --- | ---: |",
        "| post-disaster `street_only` | 0.6500 +/- 0.0131 |",
        "| post-disaster `remote_only` | 0.5825 +/- 0.0079 |",
        "| post-disaster `concat` | 0.6599 +/- 0.0219 |",
        "| post-disaster `crossview` | 0.6416 +/- 0.0401 |",
        "",
        "## Val-Selected Test Metrics",
        "",
        "| Feature set | Selected model | Val macro-F1 | Test macro-F1 | Balanced acc | Accuracy | F1 mild | F1 Moderate | F1 Severe |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in selected.to_dict("records"):
        lines.append(
            "| {feature_set} | {model} | {selection_macro_f1:.4f} | {macro_f1:.4f} | "
            "{balanced_accuracy:.4f} | {accuracy:.4f} | {f1_mild:.4f} | {f1_Moderate:.4f} | "
            "{f1_Severe:.4f} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Logistic Linear Probe On Test",
            "",
            "| Feature set | Test macro-F1 | Balanced acc | Accuracy |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    logistic = metrics[
        metrics["model"].eq("logistic_balanced")
        & metrics["eval_split"].eq("test")
    ].sort_values("macro_f1", ascending=False)
    for row in logistic.to_dict("records"):
        lines.append(
            "| {feature_set} | {macro_f1:.4f} | {balanced_accuracy:.4f} | {accuracy:.4f} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Feature Inventory",
            "",
            "| Feature set | Columns | All-missing rows |",
            "| --- | ---: | ---: |",
        ]
    )
    for row in inventory.to_dict("records"):
        lines.append(
            f"| {row['feature_set']} | {int(row['n_feature_columns'])} | {int(row['missing_all_rows'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "ian_hurricane_original",
    )
    parser.add_argument(
        "--environmental-csv",
        type=Path,
        default=(
            REPO_ROOT
            / "data"
            / "reference"
            / "external_validation"
            / "ian_full_stack"
            / "environmental_features"
            / "sample_environmental_features.csv"
        ),
    )
    parser.add_argument(
        "--hazard-csv",
        type=Path,
        default=(
            REPO_ROOT
            / "data"
            / "reference"
            / "external_validation"
            / "ian_full_stack"
            / "hazard_features"
            / "sample_hazard_features.csv"
        ),
    )
    parser.add_argument(
        "--alphaearth-csv",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "ian_alphaearth_2021.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "ian_full_stack" / "nonstreet_stack",
    )
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = run_validation(
        split_dir=args.split_dir,
        environmental_csv=args.environmental_csv,
        hazard_csv=args.hazard_csv,
        alphaearth_csv=args.alphaearth_csv,
        output_dir=args.output_dir,
        seed=args.seed,
    )
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
