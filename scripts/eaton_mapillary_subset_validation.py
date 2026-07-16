#!/usr/bin/env python
"""Evaluate Eaton Mapillary pre-event subsets (`good` and `matched`).

This is the wildfire counterpart to the Ian Mapillary subset analysis. The
Eaton discussion experiment focuses on the relative contribution of pre-event
street-level imagery and AlphaEarth, while using existing post-disaster
CrossViewGate street/remote models as the development-role reference.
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

from prepstreet.embeddings import extract_image_embeddings  # noqa: E402
from prepstreet.experiments import align_features, concat_features, feature_matrix, tabular_features  # noqa: E402


CLASS_ORDER = ("no_or_trace_damage", "damaged_repairable", "destroyed")
ROLE_NAMES = ("model_fit", "model_validation", "spatial_confirmation")
POST_MODES = ("street_only", "remote_only")
POST_SEEDS = (42, 123, 456, 789, 1011)
SUBSET_ORDER = ("good", "matched")
NUMERIC_LABEL_MAP = {
    "0": "no_or_trace_damage",
    "1": "damaged_repairable",
    "2": "destroyed",
    0: "no_or_trace_damage",
    1: "damaged_repairable",
    2: "destroyed",
}


def relative_text(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        pass
    try:
        return "../" + str(path.resolve().relative_to(REPO_ROOT.parent)).replace("\\", "/")
    except ValueError:
        return str(path)


def read_role(split_dir: Path, role: str) -> pd.DataFrame:
    path = split_dir / f"{role}.csv"
    if not path.is_file():
        raise FileNotFoundError(path)
    frame = pd.read_csv(
        path,
        dtype={
            "sample_id": str,
            "pair_id": str,
            "dependency_group_id": str,
            "attachment_id": str,
            "spatial_block_id": str,
            "tile_id": str,
            "split_dependency_group_id": str,
        },
    )
    frame = frame.copy()
    frame["protocol_role"] = role
    frame["target"] = frame["label_name"]
    return frame


def load_eaton_data(split_dir: Path, matches: pd.DataFrame) -> pd.DataFrame:
    frames = [read_role(split_dir, role) for role in ROLE_NAMES]
    data = pd.concat(frames, ignore_index=True).sort_values("sample_id").reset_index(drop=True)
    if data["sample_id"].duplicated().any():
        dupes = data.loc[data["sample_id"].duplicated(), "sample_id"].head().tolist()
        raise ValueError(f"Sample IDs are not unique across Eaton roles: {dupes}")
    required = {"sample_id", "latitude", "longitude", "label", "label_name", "spatial_block_id"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Eaton split is missing columns: {missing}")
    match_cols = [
        "sample_id",
        "quality",
        "status",
        "local_image_path",
        "candidate_id",
        "candidate_lat",
        "candidate_lon",
        "candidate_captured_at_utc",
        "distance_m",
        "match_score",
    ]
    merged = data.merge(matches[match_cols], on="sample_id", how="left", validate="one_to_one")
    merged["quality"] = merged["quality"].fillna("missing")
    merged["status"] = merged["status"].fillna("no_pre_event_candidate")
    merged["is_matched"] = merged["candidate_id"].fillna("").astype(str).str.len().gt(0)
    merged["is_good"] = merged["quality"].eq("good")
    return merged


def load_matches(path: Path) -> pd.DataFrame:
    matches = pd.read_csv(path, dtype=str, keep_default_na=False)
    matches["is_matched"] = matches["candidate_id"].astype(str).str.len().gt(0)
    matches["is_good"] = matches["quality"].eq("good")
    return matches


def subset_mask(data: pd.DataFrame, subset: str) -> pd.Series:
    if subset == "good":
        return data["is_good"]
    if subset == "matched":
        return data["is_matched"]
    raise ValueError(f"Unknown subset: {subset}")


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


def metrics_from_labels(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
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


def build_pre_image_manifest(data: pd.DataFrame, output_dir: Path) -> Path:
    matched = data[data["is_matched"]].copy()
    rows = matched[
        [
            "sample_id",
            "protocol_role",
            "local_image_path",
            "quality",
            "distance_m",
            "candidate_id",
            "candidate_captured_at_utc",
        ]
    ].copy()
    missing = [
        str(path)
        for path in rows["local_image_path"]
        if path and not (REPO_ROOT / path).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing downloaded Eaton Mapillary images, first examples: {missing[:5]}")
    manifest_path = output_dir / "pre_mapillary_image_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(manifest_path, index=False)
    return manifest_path


def prefixed_features(path: Path, prefix: str, data: pd.DataFrame) -> pd.DataFrame:
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    return align_features(data, tabular_features(raw, prefix=prefix))


def build_feature_sets(
    *,
    data: pd.DataFrame,
    pre_deep_all: pd.DataFrame,
    alphaearth_csv: Path,
) -> dict[str, pd.DataFrame]:
    pre_deep = align_features(data, pre_deep_all)
    alphaearth = prefixed_features(alphaearth_csv, "ae", data)
    return {
        "pre_mapillary_image_deep": pre_deep,
        "alphaearth_overhead": alphaearth,
        "pre_mapillary_alphaearth": concat_features(pre_deep, alphaearth),
    }


def evaluate_subset_fit(
    *,
    data_all: pd.DataFrame,
    pre_deep_all: pd.DataFrame,
    alphaearth_csv: Path,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics_rows: list[dict[str, Any]] = []
    prediction_frames: list[pd.DataFrame] = []
    inventory_rows: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []

    for subset in SUBSET_ORDER:
        data = data_all[subset_mask(data_all, subset)].copy().reset_index(drop=True)
        for role, group in data.groupby("protocol_role"):
            for label in CLASS_ORDER:
                count_rows.append(
                    {
                        "subset": subset,
                        "protocol_role": role,
                        "target": label,
                        "n_samples": int(group["target"].eq(label).sum()),
                    }
                )

        feature_sets = build_feature_sets(data=data, pre_deep_all=pre_deep_all, alphaearth_csv=alphaearth_csv)
        role_indices = {role: data.index[data["protocol_role"].eq(role)].to_numpy() for role in ROLE_NAMES}
        y = data["target"].to_numpy()
        train_idx = role_indices["model_fit"]
        if len(train_idx) == 0:
            raise ValueError(f"No model_fit samples available for subset {subset}")

        for feature_set, features in feature_sets.items():
            x = feature_matrix(features)
            inventory_rows.append(
                {
                    "protocol": "subset_fit",
                    "subset": subset,
                    "feature_set": feature_set,
                    "n_feature_columns": int(x.shape[1]),
                    "missing_all_rows": int(pd.DataFrame(x).isna().all(axis=1).sum()),
                }
            )
            for model_name, model in classification_models(seed).items():
                model.fit(x[train_idx], y[train_idx])
                for role in ROLE_NAMES:
                    idx = role_indices[role]
                    if len(idx) == 0:
                        continue
                    y_true = y[idx]
                    y_pred = model.predict(x[idx])
                    row = {
                        "protocol": "subset_fit",
                        "subset": subset,
                        "feature_set": feature_set,
                        "model": model_name,
                        "seed": seed,
                        "fit_role": "model_fit",
                        "eval_role": role,
                        "n_samples": int(len(idx)),
                        "n_spatial_blocks": int(data.iloc[idx]["spatial_block_id"].nunique()),
                    }
                    row.update(metrics_from_labels(y_true, y_pred))
                    metrics_rows.append(row)

                    pred_frame = data.iloc[idx][
                        [
                            "sample_id",
                            "protocol_role",
                            "label",
                            "label_name",
                            "target",
                            "quality",
                            "spatial_block_id",
                            "tile_id",
                        ]
                    ].copy()
                    pred_frame.insert(1, "subset", subset)
                    pred_frame.insert(2, "feature_set", feature_set)
                    pred_frame.insert(3, "model", model_name)
                    pred_frame["prediction"] = y_pred
                    prediction_frames.append(pred_frame)

    metrics = pd.DataFrame(metrics_rows)
    selected = select_by_model_validation(metrics)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    return metrics, selected, pd.DataFrame(count_rows), pd.DataFrame(inventory_rows), predictions


def select_by_model_validation(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (protocol, subset, feature_set), group in metrics.groupby(["protocol", "subset", "feature_set"]):
        validation = group[group["eval_role"].eq("model_validation")].sort_values(
            ["macro_f1", "balanced_accuracy"],
            ascending=False,
        )
        if validation.empty:
            continue
        best = validation.iloc[0]
        selected = group[group["model"].eq(best["model"])].copy()
        selected["selection_role"] = "model_validation"
        selected["selection_macro_f1"] = float(best["macro_f1"])
        rows.extend(selected.to_dict("records"))
    return pd.DataFrame(rows).sort_values(["subset", "feature_set", "eval_role"])


def evaluate_existing_alphaearth(predictions_csv: Path, data_all: pd.DataFrame) -> pd.DataFrame:
    predictions = pd.read_csv(predictions_csv, dtype=str, keep_default_na=False)
    rows: list[dict[str, Any]] = []
    for subset in SUBSET_ORDER:
        ids = set(data_all.loc[subset_mask(data_all, subset), "sample_id"])
        frame = predictions[predictions["sample_id"].isin(ids)].copy()
        for (feature_set, model, role), group in frame.groupby(["feature_set", "model", "protocol_role"]):
            if role not in ROLE_NAMES:
                continue
            row = {
                "protocol": "full_fit_existing_alphaearth",
                "subset": subset,
                "feature_set": feature_set,
                "model": model,
                "eval_role": role,
                "n_samples": int(len(group)),
            }
            row.update(metrics_from_labels(group["label_name"].to_numpy(), group["prediction_name"].to_numpy()))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["subset", "eval_role", "feature_set", "model"])


def evaluate_post_predictions(models_root: Path, data_all: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for subset in SUBSET_ORDER:
        ids = set(data_all.loc[subset_mask(data_all, subset), "sample_id"])
        for mode in POST_MODES:
            for seed in POST_SEEDS:
                for role in ("model_validation",):
                    path = models_root / f"{mode}_seed{seed}" / f"{role}_predictions.csv"
                    if not path.is_file():
                        continue
                    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
                    frame = frame[frame["sample_id"].isin(ids)].copy()
                    if frame.empty:
                        continue
                    y_true = frame["target_name"].to_numpy()
                    y_pred = frame["prediction_name"].to_numpy()
                    row = {
                        "protocol": "crossviewgate_full_fit",
                        "subset": subset,
                        "feature_set": f"post_disaster_{mode}",
                        "model": mode,
                        "seed": int(seed),
                        "eval_role": role,
                        "n_samples": int(len(frame)),
                    }
                    row.update(metrics_from_labels(y_true, y_pred))
                    rows.append(row)
    metrics = pd.DataFrame(rows)
    if metrics.empty:
        return metrics, metrics
    summary = (
        metrics.groupby(["subset", "feature_set", "model", "eval_role"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_samples=("n_samples", "mean"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            accuracy_mean=("accuracy", "mean"),
            f1_no_or_trace_damage_mean=("f1_no_or_trace_damage", "mean"),
            f1_damaged_repairable_mean=("f1_damaged_repairable", "mean"),
            f1_destroyed_mean=("f1_destroyed", "mean"),
        )
        .sort_values(["subset", "eval_role", "macro_f1_mean"], ascending=[True, True, False])
    )
    return metrics, summary


def build_model_validation_comparison(
    *,
    subset_selected: pd.DataFrame,
    existing_alphaearth: pd.DataFrame,
    post_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for subset in SUBSET_ORDER:
        post = post_summary[
            post_summary["subset"].eq(subset)
            & post_summary["eval_role"].eq("model_validation")
        ].copy()
        for row in post.to_dict("records"):
            rows.append(
                {
                    "subset": subset,
                    "source": "post_disaster_crossviewgate",
                    "feature_set": row["feature_set"],
                    "model": row["model"],
                    "eval_role": "model_validation",
                    "n_eval": int(row["n_samples"]),
                    "macro_f1": float(row["macro_f1_mean"]),
                    "macro_f1_std": float(row["macro_f1_std"]) if pd.notna(row["macro_f1_std"]) else np.nan,
                    "balanced_accuracy": float(row["balanced_accuracy_mean"]),
                    "accuracy": float(row["accuracy_mean"]),
                }
            )

        existing = existing_alphaearth[
            existing_alphaearth["subset"].eq(subset)
            & existing_alphaearth["eval_role"].eq("model_validation")
            & existing_alphaearth["model"].eq("logistic_balanced")
        ]
        for row in existing.to_dict("records"):
            rows.append(
                {
                    "subset": subset,
                    "source": "existing_full_fit_alphaearth",
                    "feature_set": row["feature_set"],
                    "model": row["model"],
                    "eval_role": "model_validation",
                    "n_eval": int(row["n_samples"]),
                    "macro_f1": float(row["macro_f1"]),
                    "macro_f1_std": np.nan,
                    "balanced_accuracy": float(row["balanced_accuracy"]),
                    "accuracy": float(row["accuracy"]),
                }
            )

        subset_table = subset_selected[
            subset_selected["subset"].eq(subset)
            & subset_selected["eval_role"].eq("model_validation")
        ]
        for row in subset_table.to_dict("records"):
            rows.append(
                {
                    "subset": subset,
                    "source": "subset_fit_pre_event",
                    "feature_set": row["feature_set"],
                    "model": row["model"],
                    "eval_role": "model_validation",
                    "n_eval": int(row["n_samples"]),
                    "macro_f1": float(row["macro_f1"]),
                    "macro_f1_std": np.nan,
                    "balanced_accuracy": float(row["balanced_accuracy"]),
                    "accuracy": float(row["accuracy"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["subset", "macro_f1"], ascending=[True, False])


def build_spatial_confirmation_table(
    *,
    subset_selected: pd.DataFrame,
    existing_alphaearth: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for subset in SUBSET_ORDER:
        existing = existing_alphaearth[
            existing_alphaearth["subset"].eq(subset)
            & existing_alphaearth["eval_role"].eq("spatial_confirmation")
            & existing_alphaearth["model"].eq("logistic_balanced")
        ]
        for row in existing.to_dict("records"):
            rows.append(
                {
                    "subset": subset,
                    "source": "existing_full_fit_alphaearth",
                    "feature_set": row["feature_set"],
                    "model": row["model"],
                    "eval_role": "spatial_confirmation",
                    "n_eval": int(row["n_samples"]),
                    "macro_f1": float(row["macro_f1"]),
                    "balanced_accuracy": float(row["balanced_accuracy"]),
                    "accuracy": float(row["accuracy"]),
                }
            )
        selected = subset_selected[
            subset_selected["subset"].eq(subset)
            & subset_selected["eval_role"].eq("spatial_confirmation")
        ]
        for row in selected.to_dict("records"):
            rows.append(
                {
                    "subset": subset,
                    "source": "subset_fit_pre_event",
                    "feature_set": row["feature_set"],
                    "model": row["model"],
                    "eval_role": "spatial_confirmation",
                    "n_eval": int(row["n_samples"]),
                    "macro_f1": float(row["macro_f1"]),
                    "balanced_accuracy": float(row["balanced_accuracy"]),
                    "accuracy": float(row["accuracy"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["subset", "macro_f1"], ascending=[True, False])


def format_score(row: dict[str, Any]) -> str:
    std = row.get("macro_f1_std")
    if pd.notna(std):
        return f"{row['macro_f1']:.4f} +/- {std:.4f}"
    return f"{row['macro_f1']:.4f}"


def build_summary(
    *,
    counts: pd.DataFrame,
    model_validation: pd.DataFrame,
    spatial_confirmation: pd.DataFrame,
    post_summary: pd.DataFrame,
    backbone: str,
) -> str:
    lines = [
        "# Eaton Mapillary Good/Matched Subset Validation",
        "",
        f"Pre-event image embedding backbone: `{backbone}`.",
        "",
        "## Subset Sizes",
        "",
        "| Subset | Role | No/trace | Repairable | Destroyed | Total |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    pivot = counts.pivot_table(
        index=["subset", "protocol_role"],
        columns="target",
        values="n_samples",
        fill_value=0,
        aggfunc="sum",
    )
    for subset in SUBSET_ORDER:
        for role in ROLE_NAMES:
            if (subset, role) not in pivot.index:
                continue
            row = pivot.loc[(subset, role)]
            total = int(sum(row.get(label, 0) for label in CLASS_ORDER))
            lines.append(
                f"| {subset} | {role} | {int(row.get('no_or_trace_damage', 0))} | "
                f"{int(row.get('damaged_repairable', 0))} | {int(row.get('destroyed', 0))} | {total} |"
            )

    lines.extend(
        [
            "",
            "## Model-Validation Comparison",
            "",
            "This role is the only Eaton role with existing post-disaster image predictions for the matched samples.",
            "",
            "| Subset | Source | Feature set | Model | n | Macro-F1 | Balanced acc | Accuracy |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in model_validation.to_dict("records"):
        lines.append(
            "| {subset} | {source} | `{feature_set}` | `{model}` | {n_eval} | {score} | "
            "{balanced_accuracy:.4f} | {accuracy:.4f} |".format(
                score=format_score(row),
                **row,
            )
        )

    lines.extend(
        [
            "",
            "## Spatial Confirmation",
            "",
            "No post-disaster image baseline predictions are available for this reserved spatial role, so this table reports pre-event methods only.",
            "",
            "| Subset | Source | Feature set | Model | n | Macro-F1 | Balanced acc | Accuracy |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in spatial_confirmation.to_dict("records"):
        lines.append(
            "| {subset} | {source} | `{feature_set}` | `{model}` | {n_eval} | {macro_f1:.4f} | "
            "{balanced_accuracy:.4f} | {accuracy:.4f} |".format(**row)
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `matched` includes all Eaton samples with a pre-event Mapillary best match; `good` keeps matches within 50 m.",
            "- Eaton is treated as a cross-hazard discussion case, not a second primary hurricane validation event.",
            "- Existing post-disaster rows are CrossViewGate models trained on full Eaton `model_fit` and rescored on matched `model_validation` samples.",
            "- Subset-fit rows train only on matched `model_fit`, select LR/RF by `model_validation`, and then report the same selected model on `spatial_confirmation`.",
            "- Middle-class support is very small in the matched wildfire subset, so macro-F1 should be read with the class counts above.",
            "",
            "## Output Tables",
            "",
            "- `model_validation_comparison.csv`: direct matched-subset comparison with post-disaster baselines.",
            "- `spatial_confirmation_pre_event.csv`: pre-event methods on the reserved spatial-confirmation role.",
            "- `subset_fit_val_selected_metrics.csv`: all roles for the validation-selected subset-fit models.",
            "- `post_baseline_subset_summary.csv`: five-seed post-disaster image summaries on matched model-validation samples.",
        ]
    )
    if post_summary.empty:
        lines.append("- Post-disaster summary was empty because no baseline prediction files were found.")
    lines.append("")
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matches = load_matches(args.matches_csv)
    data_all = load_eaton_data(args.split_dir, matches)

    pre_manifest = build_pre_image_manifest(data_all, args.output_dir)
    pre_deep_all = extract_image_embeddings(
        manifest_csv=pre_manifest,
        data_root=REPO_ROOT,
        image_column="local_image_path",
        cache_path=args.pre_embedding_cache,
        backbone=args.backbone,
        batch_size=args.batch_size,
        force=args.force_embeddings,
    )

    subset_metrics, subset_selected, counts, inventory, subset_predictions = evaluate_subset_fit(
        data_all=data_all,
        pre_deep_all=pre_deep_all,
        alphaearth_csv=args.alphaearth_csv,
        seed=args.seed,
    )
    existing_alphaearth = evaluate_existing_alphaearth(args.alphaearth_predictions_csv, data_all)
    post_metrics, post_summary = evaluate_post_predictions(args.crossview_models_root, data_all)
    model_validation = build_model_validation_comparison(
        subset_selected=subset_selected,
        existing_alphaearth=existing_alphaearth,
        post_summary=post_summary,
    )
    spatial_confirmation = build_spatial_confirmation_table(
        subset_selected=subset_selected,
        existing_alphaearth=existing_alphaearth,
    )

    files = {
        "subset_counts": args.output_dir / "subset_counts.csv",
        "pre_mapillary_image_manifest": pre_manifest,
        "subset_fit_metrics": args.output_dir / "subset_fit_metrics.csv",
        "subset_fit_val_selected_metrics": args.output_dir / "subset_fit_val_selected_metrics.csv",
        "subset_fit_predictions": args.output_dir / "subset_fit_predictions.csv",
        "feature_inventory": args.output_dir / "feature_inventory.csv",
        "existing_alphaearth_subset_metrics": args.output_dir / "existing_alphaearth_subset_metrics.csv",
        "post_baseline_subset_metrics": args.output_dir / "post_baseline_subset_metrics.csv",
        "post_baseline_subset_summary": args.output_dir / "post_baseline_subset_summary.csv",
        "model_validation_comparison": args.output_dir / "model_validation_comparison.csv",
        "spatial_confirmation_pre_event": args.output_dir / "spatial_confirmation_pre_event.csv",
        "summary": args.output_dir / "summary.md",
        "run_profile": args.output_dir / "run_profile.json",
    }
    counts.to_csv(files["subset_counts"], index=False)
    subset_metrics.to_csv(files["subset_fit_metrics"], index=False)
    subset_selected.to_csv(files["subset_fit_val_selected_metrics"], index=False)
    subset_predictions.to_csv(files["subset_fit_predictions"], index=False)
    inventory.to_csv(files["feature_inventory"], index=False)
    existing_alphaearth.to_csv(files["existing_alphaearth_subset_metrics"], index=False)
    post_metrics.to_csv(files["post_baseline_subset_metrics"], index=False)
    post_summary.to_csv(files["post_baseline_subset_summary"], index=False)
    model_validation.to_csv(files["model_validation_comparison"], index=False)
    spatial_confirmation.to_csv(files["spatial_confirmation_pre_event"], index=False)
    files["summary"].write_text(
        build_summary(
            counts=counts,
            model_validation=model_validation,
            spatial_confirmation=spatial_confirmation,
            post_summary=post_summary,
            backbone=args.backbone,
        ),
        encoding="utf-8",
    )

    payload = {
        "schema_version": "eaton-mapillary-subset-validation-v1",
        "split_dir": relative_text(args.split_dir),
        "matches_csv": relative_text(args.matches_csv),
        "output_dir": relative_text(args.output_dir),
        "backbone": args.backbone,
        "seed": int(args.seed),
        "subsets": {
            subset: {
                role: int(
                    counts[
                        counts["subset"].eq(subset)
                        & counts["protocol_role"].eq(role)
                    ]["n_samples"].sum()
                )
                for role in ROLE_NAMES
            }
            for subset in SUBSET_ORDER
        },
        "files": {name: relative_text(path) for name, path in files.items()},
        "pre_embedding_cache": relative_text(args.pre_embedding_cache),
        "crossview_models_root": relative_text(args.crossview_models_root),
    }
    files["run_profile"].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "eaton_component_direction_v1",
    )
    parser.add_argument(
        "--matches-csv",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "eaton_pre_mapillary" / "best_matches.csv",
    )
    parser.add_argument(
        "--alphaearth-csv",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "eaton_alphaearth_2024.csv",
    )
    parser.add_argument(
        "--alphaearth-predictions-csv",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "reference"
        / "external_validation"
        / "eaton_alphaearth_2024"
        / "predictions.csv",
    )
    parser.add_argument(
        "--crossview-models-root",
        type=Path,
        default=REPO_ROOT.parent
        / "CrossViewGate"
        / "outputs"
        / "eaton_component_direction_v1"
        / "development_models_protocol_v1"
        / "models",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "reference"
        / "external_validation"
        / "eaton_pre_mapillary"
        / "subset_validation",
    )
    parser.add_argument(
        "--pre-embedding-cache",
        type=Path,
        default=REPO_ROOT / "outputs" / "features" / "eaton_mapillary_pre_image_deep_embeddings.csv",
    )
    parser.add_argument("--backbone", default="dinov2_vitb14")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--force-embeddings", action="store_true")
    return parser.parse_args()


def main() -> None:
    payload = run(parse_args())
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
