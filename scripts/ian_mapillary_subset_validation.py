#!/usr/bin/env python
"""Evaluate Ian Mapillary pre-event subsets (`good` and `matched`).

The script separates two questions:

1. How do existing full-Ian post-disaster CrossViewGate models score on the
   subset of Ian test samples with pre-event Mapillary coverage?
2. Within that same coverage-limited subset, how much signal is available from
   pre-event Mapillary image embeddings, AlphaEarth, hazard, and their stacks?
"""

from __future__ import annotations

import argparse
import json
import re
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


CLASS_ORDER = ("mild", "Moderate", "Severe")
LABEL_MAP = {
    "0": "mild",
    "1": "Moderate",
    "2": "Severe",
    "0_MinorDamage": "mild",
    "1_ModerateDamage": "Moderate",
    "2_SevereDamage": "Severe",
}
NUMERIC_LABEL_MAP = {0: "mild", 1: "Moderate", 2: "Severe"}
SPLIT_NAMES = ("train", "val", "test")
POST_MODES = ("street_only", "remote_only", "concat", "crossview")
POST_SEEDS = (42, 123, 456, 789, 1011)
SUBSET_ORDER = ("good", "matched")


def relative_text(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        pass
    try:
        return "../" + str(path.resolve().relative_to(REPO_ROOT.parent)).replace("\\", "/")
    except ValueError:
        return str(path)


def read_split(split_dir: Path, split: str) -> pd.DataFrame:
    path = split_dir / f"{split}.csv"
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
    data = pd.concat([read_split(split_dir, split) for split in SPLIT_NAMES], ignore_index=True)
    return data.sort_values("sample_id").reset_index(drop=True)


def load_matches(path: Path) -> pd.DataFrame:
    matches = pd.read_csv(path, dtype=str, keep_default_na=False)
    matches["is_matched"] = matches["candidate_id"].astype(str).str.len().gt(0)
    matches["is_good"] = matches["quality"].eq("good")
    return matches


def subset_mask(matches: pd.DataFrame, subset: str) -> pd.Series:
    if subset == "good":
        return matches["is_good"]
    if subset == "matched":
        return matches["is_matched"]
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


def build_pre_image_manifest(matches: pd.DataFrame, output_dir: Path) -> Path:
    matched = matches[matches["is_matched"]].copy()
    rows = matched[["sample_id", "local_image_path", "quality", "distance_m", "heading_delta_deg"]].copy()
    missing = [
        str(path)
        for path in rows["local_image_path"]
        if path and not (REPO_ROOT / path).is_file()
    ]
    if missing:
        raise FileNotFoundError(f"Missing downloaded Mapillary images, first examples: {missing[:5]}")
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
    environmental_csv: Path,
    hazard_csv: Path,
    alphaearth_csv: Path,
) -> dict[str, pd.DataFrame]:
    pre_deep = align_features(data, pre_deep_all)
    env = prefixed_features(environmental_csv, "env", data)
    hazard = prefixed_features(hazard_csv, "hazard", data)
    alphaearth = prefixed_features(alphaearth_csv, "ae", data)
    return {
        "pre_mapillary_image_deep": pre_deep,
        "alphaearth_overhead": alphaearth,
        "hazard_alphaearth": concat_features(hazard, alphaearth),
        "pre_mapillary_alphaearth": concat_features(pre_deep, alphaearth),
        "pre_mapillary_env_hazard_alphaearth": concat_features(pre_deep, env, hazard, alphaearth),
    }


def evaluate_subset_fit(
    *,
    data_all: pd.DataFrame,
    matches: pd.DataFrame,
    pre_deep_all: pd.DataFrame,
    environmental_csv: Path,
    hazard_csv: Path,
    alphaearth_csv: Path,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metrics_rows: list[dict[str, Any]] = []
    inventory_rows: list[dict[str, Any]] = []
    count_rows: list[dict[str, Any]] = []

    data_with_matches = data_all.merge(
        matches[["sample_id", "quality", "is_matched", "is_good"]],
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    data_with_matches[["is_matched", "is_good"]] = data_with_matches[["is_matched", "is_good"]].fillna(False)

    for subset in SUBSET_ORDER:
        ids = set(matches.loc[subset_mask(matches, subset), "sample_id"])
        data = data_with_matches[data_with_matches["sample_id"].isin(ids)].copy().reset_index(drop=True)
        for split, group in data.groupby("split"):
            for label in CLASS_ORDER:
                count_rows.append(
                    {
                        "subset": subset,
                        "split": split,
                        "target": label,
                        "n_samples": int(group["target"].eq(label).sum()),
                    }
                )
        feature_sets = build_feature_sets(
            data=data,
            pre_deep_all=pre_deep_all,
            environmental_csv=environmental_csv,
            hazard_csv=hazard_csv,
            alphaearth_csv=alphaearth_csv,
        )
        split_indices = {split: data.index[data["split"].eq(split)].to_numpy() for split in SPLIT_NAMES}
        y = data["target"].to_numpy()
        train_idx = split_indices["train"]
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
                for split in SPLIT_NAMES:
                    idx = split_indices[split]
                    row = {
                        "protocol": "subset_fit",
                        "subset": subset,
                        "feature_set": feature_set,
                        "model": model_name,
                        "seed": seed,
                        "fit_split": "train",
                        "eval_split": split,
                        "n_samples": int(len(idx)),
                        "n_spatial_blocks": int(data.iloc[idx]["spatial_block_id"].nunique()),
                    }
                    row.update(metrics_from_labels(y[idx], model.predict(x[idx])))
                    metrics_rows.append(row)

    metrics = pd.DataFrame(metrics_rows)
    selected = select_by_validation(metrics)
    return metrics, selected, pd.DataFrame(count_rows), pd.DataFrame(inventory_rows)


def select_by_validation(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (protocol, subset, feature_set), group in metrics.groupby(["protocol", "subset", "feature_set"]):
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
    return pd.DataFrame(rows).sort_values(["subset", "macro_f1"], ascending=[True, False])


def evaluate_existing_nonstreet(predictions_csv: Path, matches: pd.DataFrame) -> pd.DataFrame:
    predictions = pd.read_csv(predictions_csv, dtype=str, keep_default_na=False)
    rows: list[dict[str, Any]] = []
    for subset in SUBSET_ORDER:
        ids = set(matches.loc[subset_mask(matches, subset), "sample_id"])
        frame = predictions[predictions["sample_id"].isin(ids)].copy()
        for (feature_set, model, split), group in frame.groupby(["feature_set", "model", "split"]):
            if split not in {"val", "test"}:
                continue
            row = {
                "protocol": "full_fit_existing_nonstreet",
                "subset": subset,
                "feature_set": feature_set,
                "model": model,
                "eval_split": split,
                "n_samples": int(len(group)),
            }
            row.update(metrics_from_labels(group["target"].to_numpy(), group["prediction"].to_numpy()))
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["subset", "eval_split", "feature_set", "model"])


def parse_crossview_sample_id(value: Any) -> str:
    text = str(value)
    match = re.search(r"\d+", text)
    if not match:
        raise ValueError(f"Could not parse sample_id from {value!r}")
    return f"{int(match.group(0)):06d}"


def evaluate_crossview_post_predictions(crossview_root: Path, matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for subset in SUBSET_ORDER:
        ids = set(matches.loc[subset_mask(matches, subset), "sample_id"])
        for mode in POST_MODES:
            for seed in POST_SEEDS:
                for split in ("val", "test"):
                    path = crossview_root / f"{mode}_seed{seed}" / f"{split}_predictions.csv"
                    if not path.is_file():
                        continue
                    frame = pd.read_csv(path)
                    frame["sample_id"] = frame["sample_id"].map(parse_crossview_sample_id)
                    frame = frame[frame["sample_id"].isin(ids)].copy()
                    y_true = frame["target"].astype(int).map(NUMERIC_LABEL_MAP).to_numpy()
                    y_pred = frame["prediction"].astype(int).map(NUMERIC_LABEL_MAP).to_numpy()
                    row = {
                        "protocol": "crossviewgate_full_fit",
                        "subset": subset,
                        "feature_set": f"post_disaster_{mode}",
                        "model": mode,
                        "seed": int(seed),
                        "eval_split": split,
                        "n_samples": int(len(frame)),
                    }
                    row.update(metrics_from_labels(y_true, y_pred))
                    rows.append(row)
    metrics = pd.DataFrame(rows)
    summary = (
        metrics.groupby(["subset", "feature_set", "model", "eval_split"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            n_samples=("n_samples", "mean"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            accuracy_mean=("accuracy", "mean"),
            f1_mild_mean=("f1_mild", "mean"),
            f1_Moderate_mean=("f1_Moderate", "mean"),
            f1_Severe_mean=("f1_Severe", "mean"),
        )
        .sort_values(["subset", "eval_split", "macro_f1_mean"], ascending=[True, True, False])
    )
    return metrics, summary


def build_main_comparison(
    *,
    subset_selected: pd.DataFrame,
    existing_nonstreet: pd.DataFrame,
    post_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for subset in SUBSET_ORDER:
        post = post_summary[
            post_summary["subset"].eq(subset)
            & post_summary["eval_split"].eq("test")
        ].copy()
        for row in post.to_dict("records"):
            rows.append(
                {
                    "subset": subset,
                    "source": "post_disaster_crossviewgate",
                    "feature_set": row["feature_set"],
                    "model": row["model"],
                    "n_test": int(row["n_samples"]),
                    "macro_f1": float(row["macro_f1_mean"]),
                    "macro_f1_std": float(row["macro_f1_std"]) if pd.notna(row["macro_f1_std"]) else np.nan,
                    "balanced_accuracy": float(row["balanced_accuracy_mean"]),
                    "accuracy": float(row["accuracy_mean"]),
                }
            )
        for feature_set in ("alphaearth_overhead", "hazard_alphaearth", "env_hazard_alphaearth"):
            table = existing_nonstreet[
                existing_nonstreet["subset"].eq(subset)
                & existing_nonstreet["eval_split"].eq("test")
                & existing_nonstreet["feature_set"].eq(feature_set)
                & existing_nonstreet["model"].eq("logistic_balanced")
            ]
            if table.empty:
                continue
            row = table.iloc[0]
            rows.append(
                {
                    "subset": subset,
                    "source": "existing_full_fit_nonstreet",
                    "feature_set": feature_set,
                    "model": "logistic_balanced",
                    "n_test": int(row["n_samples"]),
                    "macro_f1": float(row["macro_f1"]),
                    "macro_f1_std": np.nan,
                    "balanced_accuracy": float(row["balanced_accuracy"]),
                    "accuracy": float(row["accuracy"]),
                }
            )
        subset_table = subset_selected[
            subset_selected["subset"].eq(subset)
            & subset_selected["feature_set"].isin(
                [
                    "pre_mapillary_image_deep",
                    "pre_mapillary_alphaearth",
                    "pre_mapillary_env_hazard_alphaearth",
                ]
            )
        ]
        for row in subset_table.to_dict("records"):
            rows.append(
                {
                    "subset": subset,
                    "source": "subset_fit_pre_event",
                    "feature_set": row["feature_set"],
                    "model": row["model"],
                    "n_test": int(row["n_samples"]),
                    "macro_f1": float(row["macro_f1"]),
                    "macro_f1_std": np.nan,
                    "balanced_accuracy": float(row["balanced_accuracy"]),
                    "accuracy": float(row["accuracy"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["subset", "macro_f1"], ascending=[True, False])


def build_summary(
    *,
    counts: pd.DataFrame,
    main_comparison: pd.DataFrame,
    subset_selected: pd.DataFrame,
    existing_nonstreet: pd.DataFrame,
    post_summary: pd.DataFrame,
    backbone: str,
) -> str:
    lines = [
        "# Ian Mapillary Good/Matched Subset Validation",
        "",
        f"Pre-event image embedding backbone: `{backbone}`.",
        "",
        "## Subset Sizes",
        "",
        "| Subset | Split | Mild | Moderate | Severe | Total |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    pivot = counts.pivot_table(index=["subset", "split"], columns="target", values="n_samples", fill_value=0, aggfunc="sum")
    for subset in SUBSET_ORDER:
        for split in SPLIT_NAMES:
            if (subset, split) not in pivot.index:
                continue
            row = pivot.loc[(subset, split)]
            total = int(sum(row.get(label, 0) for label in CLASS_ORDER))
            lines.append(
                f"| {subset} | {split} | {int(row.get('mild', 0))} | "
                f"{int(row.get('Moderate', 0))} | {int(row.get('Severe', 0))} | {total} |"
            )

    lines.extend(
        [
            "",
            "## Main Test Comparison",
            "",
            "| Subset | Source | Feature set | Model | n test | Macro-F1 | Balanced acc | Accuracy |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in main_comparison.to_dict("records"):
        std = row.get("macro_f1_std")
        value = f"{row['macro_f1']:.4f}"
        if pd.notna(std):
            value = f"{row['macro_f1']:.4f} +/- {std:.4f}"
        lines.append(
            f"| {row['subset']} | {row['source']} | `{row['feature_set']}` | `{row['model']}` | "
            f"{int(row['n_test'])} | {value} | {row['balanced_accuracy']:.4f} | {row['accuracy']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `matched` includes all 886 Ian samples with a pre-event Mapillary best match; `good` keeps the 651 closest and view-aligned matches.",
            "- The held-out test subset is small: 50 samples for `matched` and 47 for `good`, so macro-F1 is useful as a pilot readout but should be reported with this caveat.",
            "- `post_disaster_*` rows are existing CrossViewGate full-Ian models rescored on the subset test samples; pre-event rows are frozen-image/tabular probes fit only within each Mapillary subset.",
            "- Full non-street rows use the existing full-Ian logistic probes rescored on the same subset test samples.",
            "",
            "## Output Tables",
            "",
            "- `main_comparison.csv`: compact test comparison.",
            "- `subset_fit_val_selected_test_metrics.csv`: subset-trained pre-event and tabular val-selected probes.",
            "- `crossview_post_subset_summary.csv`: five-seed post-disaster image summaries.",
            "- `existing_nonstreet_subset_metrics.csv`: full-fit Ian non-street probes rescored on each subset.",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_ian_data(args.split_dir)
    matches = load_matches(args.matches_csv)
    manifest_path = build_pre_image_manifest(matches, args.output_dir)
    pre_deep = extract_image_embeddings(
        manifest_path,
        REPO_ROOT,
        "local_image_path",
        args.pre_embedding_cache,
        backbone=args.backbone,
        batch_size=args.batch_size,
        force=args.force_embeddings,
    )

    subset_metrics, subset_selected, counts, inventory = evaluate_subset_fit(
        data_all=data,
        matches=matches,
        pre_deep_all=pre_deep,
        environmental_csv=args.environmental_csv,
        hazard_csv=args.hazard_csv,
        alphaearth_csv=args.alphaearth_csv,
        seed=args.seed,
    )
    existing_nonstreet = evaluate_existing_nonstreet(args.nonstreet_predictions_csv, matches)
    post_metrics, post_summary = evaluate_crossview_post_predictions(args.crossview_predictions_root, matches)
    main_comparison = build_main_comparison(
        subset_selected=subset_selected,
        existing_nonstreet=existing_nonstreet,
        post_summary=post_summary,
    )

    files = {
        "pre_mapillary_image_manifest": args.output_dir / "pre_mapillary_image_manifest.csv",
        "subset_counts": args.output_dir / "subset_counts.csv",
        "subset_fit_metrics": args.output_dir / "subset_fit_metrics.csv",
        "subset_fit_val_selected_test_metrics": args.output_dir / "subset_fit_val_selected_test_metrics.csv",
        "feature_inventory": args.output_dir / "feature_inventory.csv",
        "existing_nonstreet_subset_metrics": args.output_dir / "existing_nonstreet_subset_metrics.csv",
        "crossview_post_subset_metrics": args.output_dir / "crossview_post_subset_metrics.csv",
        "crossview_post_subset_summary": args.output_dir / "crossview_post_subset_summary.csv",
        "main_comparison": args.output_dir / "main_comparison.csv",
        "summary": args.output_dir / "summary.md",
        "run_profile": args.output_dir / "run_profile.json",
    }
    counts.to_csv(files["subset_counts"], index=False)
    subset_metrics.to_csv(files["subset_fit_metrics"], index=False)
    subset_selected.to_csv(files["subset_fit_val_selected_test_metrics"], index=False)
    inventory.to_csv(files["feature_inventory"], index=False)
    existing_nonstreet.to_csv(files["existing_nonstreet_subset_metrics"], index=False)
    post_metrics.to_csv(files["crossview_post_subset_metrics"], index=False)
    post_summary.to_csv(files["crossview_post_subset_summary"], index=False)
    main_comparison.to_csv(files["main_comparison"], index=False)
    files["summary"].write_text(
        build_summary(
            counts=counts,
            main_comparison=main_comparison,
            subset_selected=subset_selected,
            existing_nonstreet=existing_nonstreet,
            post_summary=post_summary,
            backbone=args.backbone,
        ),
        encoding="utf-8",
    )

    payload = {
        "schema_version": "ian-mapillary-subset-validation-v1",
        "split_dir": relative_text(args.split_dir),
        "matches_csv": relative_text(args.matches_csv),
        "output_dir": relative_text(args.output_dir),
        "backbone": args.backbone,
        "seed": int(args.seed),
        "subsets": {
            subset: {
                split: int(
                    counts[
                        counts["subset"].eq(subset)
                        & counts["split"].eq(split)
                    ]["n_samples"].sum()
                )
                for split in SPLIT_NAMES
            }
            for subset in SUBSET_ORDER
        },
        "files": {name: relative_text(path) for name, path in files.items()},
        "pre_embedding_cache": relative_text(args.pre_embedding_cache),
        "crossview_predictions_root": relative_text(args.crossview_predictions_root),
    }
    files["run_profile"].write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "ian_hurricane_original",
    )
    parser.add_argument(
        "--matches-csv",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "ian_pre_mapillary" / "best_matches.csv",
    )
    parser.add_argument(
        "--environmental-csv",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "reference"
        / "external_validation"
        / "ian_full_stack"
        / "environmental_features"
        / "sample_environmental_features.csv",
    )
    parser.add_argument(
        "--hazard-csv",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "reference"
        / "external_validation"
        / "ian_full_stack"
        / "hazard_features"
        / "sample_hazard_features.csv",
    )
    parser.add_argument(
        "--alphaearth-csv",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "ian_alphaearth_2021.csv",
    )
    parser.add_argument(
        "--nonstreet-predictions-csv",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "reference"
        / "external_validation"
        / "ian_full_stack"
        / "nonstreet_stack"
        / "predictions.csv",
    )
    parser.add_argument(
        "--crossview-predictions-root",
        type=Path,
        default=REPO_ROOT.parent
        / "CrossViewGate"
        / "outputs"
        / "multiseed_ian_spatial_v1"
        / "ian_original",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "reference"
        / "external_validation"
        / "ian_pre_mapillary"
        / "subset_validation",
    )
    parser.add_argument(
        "--pre-embedding-cache",
        type=Path,
        default=REPO_ROOT / "outputs" / "features" / "ian_mapillary_pre_image_deep_embeddings.csv",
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
