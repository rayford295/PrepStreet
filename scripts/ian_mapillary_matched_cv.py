#!/usr/bin/env python
"""Grouped 5-fold CV over the Ian pre-event Mapillary subsets (`good`, `matched`).

The fixed-split subset validation (`ian_mapillary_subset_validation.py`) reports
pre-event probes on tiny held-out test sets (47/50 samples). This script
upgrades that pilot readout to the Milton protocol: spatially grouped
cross-validation (GroupKFold by `spatial_block_id`) over every sample with a
pre-event Mapillary match, reporting per-fold macro-F1 mean +/- std plus pooled
out-of-fold metrics. A frozen post-disaster image probe (`oracle_post_image_deep`)
runs on the same folds as the apples-to-apples ceiling, mirroring the Milton
oracle design.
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
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for root in (str(SRC_ROOT), str(SCRIPTS_ROOT)):
    if root not in sys.path:
        sys.path.insert(0, root)

from prepstreet.embeddings import extract_image_embeddings  # noqa: E402
from prepstreet.experiments import align_features, concat_features, feature_matrix  # noqa: E402

import ian_mapillary_subset_validation as base  # noqa: E402


CLASS_ORDER = base.CLASS_ORDER
SUBSET_ORDER = base.SUBSET_ORDER
FEATURE_SET_ORDER = (
    "oracle_post_image_deep",
    "pre_mapillary_env_hazard_alphaearth",
    "pre_mapillary_alphaearth",
    "pre_mapillary_image_deep",
    "hazard_alphaearth",
    "alphaearth_overhead",
)


def build_post_image_manifest(data: pd.DataFrame, output_dir: Path) -> Path:
    rows = data[["sample_id", "street_view_path"]].copy()
    missing = [path for path in rows["street_view_path"] if path and not Path(path).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing post-disaster images, first examples: {missing[:5]}")
    manifest_path = output_dir / "post_image_manifest.csv"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(manifest_path, index=False)
    return manifest_path


def grouped_cv_metrics(
    *,
    data: pd.DataFrame,
    feature_sets: dict[str, pd.DataFrame],
    n_splits: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    from sklearn.model_selection import GroupKFold

    y = data["target"].to_numpy()
    groups = data["spatial_block_id"].to_numpy()
    splitter = GroupKFold(n_splits=n_splits)

    fold_rows: list[dict[str, Any]] = []
    oof_rows: list[dict[str, Any]] = []
    prediction_rows: list[pd.DataFrame] = []

    for feature_set in FEATURE_SET_ORDER:
        features = feature_sets[feature_set]
        x = feature_matrix(features)
        for model_name in ("logistic_balanced", "random_forest_balanced"):
            oof_pred = np.empty(len(data), dtype=object)
            oof_proba = np.full((len(data), len(CLASS_ORDER)), np.nan)
            for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y, groups)):
                model = base.classification_models(seed)[model_name]
                model.fit(x[train_idx], y[train_idx])
                pred = model.predict(x[test_idx])
                oof_pred[test_idx] = pred
                proba = model.predict_proba(x[test_idx])
                class_index = {label: i for i, label in enumerate(model.classes_)}
                for j, label in enumerate(CLASS_ORDER):
                    oof_proba[test_idx, j] = proba[:, class_index[label]]
                row = {
                    "feature_set": feature_set,
                    "model": model_name,
                    "seed": seed,
                    "fold": fold,
                    "n_train": int(len(train_idx)),
                    "n_test": int(len(test_idx)),
                    "n_test_blocks": int(data.iloc[test_idx]["spatial_block_id"].nunique()),
                }
                row.update(base.metrics_from_labels(y[test_idx], pred))
                fold_rows.append(row)
            oof_row = {
                "feature_set": feature_set,
                "model": model_name,
                "seed": seed,
                "n_samples": int(len(data)),
                "n_blocks": int(data["spatial_block_id"].nunique()),
            }
            oof_row.update(base.metrics_from_labels(y, oof_pred.astype(str)))
            oof_rows.append(oof_row)
            frame = pd.DataFrame(
                {
                    "sample_id": data["sample_id"].to_numpy(),
                    "spatial_block_id": data["spatial_block_id"].to_numpy(),
                    "feature_set": feature_set,
                    "model": model_name,
                    "target": y,
                    "oof_prediction": oof_pred.astype(str),
                }
            )
            for j, label in enumerate(CLASS_ORDER):
                frame[f"oof_prob_{label}"] = oof_proba[:, j]
            prediction_rows.append(frame)

    folds = pd.DataFrame(fold_rows)
    summary = (
        folds.groupby(["feature_set", "model"], as_index=False)
        .agg(
            n_folds=("fold", "nunique"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std=("macro_f1", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
        )
        .merge(
            pd.DataFrame(oof_rows)[
                ["feature_set", "model", "macro_f1", "balanced_accuracy", "accuracy"]
                + [f"f1_{name}" for name in CLASS_ORDER]
            ].rename(
                columns={
                    "macro_f1": "oof_macro_f1",
                    "balanced_accuracy": "oof_balanced_accuracy",
                    "accuracy": "oof_accuracy",
                }
            ),
            on=["feature_set", "model"],
            validate="one_to_one",
        )
        .sort_values("macro_f1_mean", ascending=False)
    )
    return folds, summary, pd.concat(prediction_rows, ignore_index=True)


def build_summary(
    *,
    counts: dict[str, dict[str, int]],
    summaries: dict[str, pd.DataFrame],
    n_splits: int,
    backbone: str,
) -> str:
    lines = [
        "# Ian Mapillary Matched-Subset Grouped CV",
        "",
        f"Protocol: {n_splits}-fold GroupKFold by `spatial_block_id` within each Mapillary",
        "coverage subset; per-fold macro-F1 mean +/- std plus pooled out-of-fold (OOF)",
        f"metrics. Image embedding backbone: `{backbone}`. `oracle_post_image_deep` is the",
        "frozen post-disaster image probe evaluated on the same folds (ceiling reference,",
        "never a pre-event input).",
        "",
        "## Subset Sizes",
        "",
        "| Subset | mild | Moderate | Severe | Total |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for subset in SUBSET_ORDER:
        row = counts[subset]
        total = sum(row.values())
        lines.append(
            f"| {subset} | {row.get('mild', 0)} | {row.get('Moderate', 0)} | {row.get('Severe', 0)} | {total} |"
        )
    for subset in SUBSET_ORDER:
        lines.extend(
            [
                "",
                f"## `{subset}` Subset Results",
                "",
                "| Feature set | Model | Macro-F1 (fold mean +/- std) | OOF macro-F1 | OOF per-class F1 (mild/Mod/Sev) |",
                "| --- | --- | --- | ---: | --- |",
            ]
        )
        for row in summaries[subset].to_dict("records"):
            per_class = " / ".join(f"{row[f'f1_{name}']:.2f}" for name in CLASS_ORDER)
            lines.append(
                f"| `{row['feature_set']}` | `{row['model']}` | "
                f"{row['macro_f1_mean']:.4f} +/- {row['macro_f1_std']:.4f} | "
                f"{row['oof_macro_f1']:.4f} | {per_class} |"
            )
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- All rows are fit within the coverage subset only; nothing is transferred from",
            "  the full-Ian fixed split, so these numbers replace the pilot n=47/50 test",
            "  readout of `ian_mapillary_subset_validation.py` with a fully-powered estimate.",
            "- `oracle_post_image_deep` uses the same frozen-probe design as the Milton",
            "  oracle: DINOv2 embeddings of the observed post-disaster street-view image.",
            "- Pre-event Mapillary coverage is 21.7% of the full Ian set; conclusions apply",
            "  to the covered subset and coverage bias should be reported alongside.",
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_all = base.load_ian_data(args.split_dir)
    matches = base.load_matches(args.matches_csv)

    pre_manifest = base.build_pre_image_manifest(matches, args.output_dir)
    pre_deep_all = extract_image_embeddings(
        pre_manifest,
        REPO_ROOT,
        "local_image_path",
        args.pre_embedding_cache,
        backbone=args.backbone,
        batch_size=args.batch_size,
    )

    matched_ids = set(matches.loc[matches["is_matched"], "sample_id"])
    data_matched = data_all[data_all["sample_id"].isin(matched_ids)].copy().reset_index(drop=True)
    post_manifest = build_post_image_manifest(data_matched, args.output_dir)
    post_deep_all = extract_image_embeddings(
        post_manifest,
        REPO_ROOT,
        "street_view_path",
        args.post_embedding_cache,
        backbone=args.backbone,
        batch_size=args.batch_size,
    )

    counts: dict[str, dict[str, int]] = {}
    summaries: dict[str, pd.DataFrame] = {}
    files: dict[str, Path] = {}
    for subset in SUBSET_ORDER:
        ids = set(matches.loc[base.subset_mask(matches, subset), "sample_id"])
        data = data_all[data_all["sample_id"].isin(ids)].copy().reset_index(drop=True)
        counts[subset] = data["target"].value_counts().to_dict()
        feature_sets = base.build_feature_sets(
            data=data,
            pre_deep_all=pre_deep_all,
            environmental_csv=args.environmental_csv,
            hazard_csv=args.hazard_csv,
            alphaearth_csv=args.alphaearth_csv,
        )
        feature_sets["oracle_post_image_deep"] = align_features(data, post_deep_all)
        folds, summary, predictions = grouped_cv_metrics(
            data=data,
            feature_sets=feature_sets,
            n_splits=args.n_splits,
            seed=args.seed,
        )
        summaries[subset] = summary
        for name, frame in (("cv_fold_metrics", folds), ("cv_summary", summary), ("oof_predictions", predictions)):
            path = args.output_dir / f"{subset}_{name}.csv"
            frame.to_csv(path, index=False)
            files[f"{subset}_{name}"] = path

    files["summary"] = args.output_dir / "summary.md"
    files["summary"].write_text(
        build_summary(counts=counts, summaries=summaries, n_splits=args.n_splits, backbone=args.backbone),
        encoding="utf-8",
    )
    files["run_profile"] = args.output_dir / "run_profile.json"
    payload = {
        "schema_version": "ian-mapillary-matched-cv-v1",
        "split_dir": base.relative_text(args.split_dir),
        "matches_csv": base.relative_text(args.matches_csv),
        "output_dir": base.relative_text(args.output_dir),
        "backbone": args.backbone,
        "seed": int(args.seed),
        "n_splits": int(args.n_splits),
        "subset_counts": counts,
        "files": {name: base.relative_text(path) for name, path in files.items()},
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
        "--output-dir",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "reference"
        / "external_validation"
        / "ian_pre_mapillary"
        / "matched_cv",
    )
    parser.add_argument(
        "--pre-embedding-cache",
        type=Path,
        default=REPO_ROOT / "outputs" / "features" / "ian_mapillary_pre_image_deep_embeddings.csv",
    )
    parser.add_argument(
        "--post-embedding-cache",
        type=Path,
        default=REPO_ROOT / "outputs" / "features" / "ian_matched_post_image_deep_embeddings.csv",
    )
    parser.add_argument("--backbone", default="dinov2_vitb14")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--n-splits", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    payload = run(parse_args())
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
