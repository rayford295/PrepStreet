"""Grouped-CV experiment suite: deep embeddings, oracle bound, multi-label semantics,
family importance, and street-segment decision utility."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .embeddings import extract_image_embeddings
from .experiments import (
    LABEL_ORDER,
    SEMANTIC_TARGETS,
    align_features,
    concat_features,
    extract_or_load_image_features,
    feature_matrix,
    tabular_features,
)
from .semantic_labels import DAMAGE_CATEGORIES

SEVERITY_SCORE = {"mild": 0.0, "Moderate": 1.0, "Severe": 2.0}
FEATURE_FAMILIES = {
    "image": ("emb_",),
    "elevation": ("env_usgs_",),
    "nsi_structures": ("env_nearest_nsi_", "env_nsi_"),
    "landcover": ("env_nlcd_",),
    "hazard": ("hazard_",),
    "aef_overhead": ("lgnd_",),
    "alphaearth_10m": ("ae_",),
}


def run_v2_experiments(
    data_root: str | Path,
    manifest_csv: str | Path = "metadata/manifest.csv",
    splits_csv: str | Path = "data/reference/spatial_context/spatial_splits.csv",
    environmental_csv: str | Path = "data/reference/spatial_context/sample_environmental_features.csv",
    hazard_csv: str | Path = "data/reference/modeling_features/sample_hazard_features.csv",
    semantic_labels_csv: str | Path = "data/reference/semantic_labels/damage_semantic_labels.csv",
    alphaearth_csv: str | Path = "data/reference/spatial_context/sample_alphaearth_embeddings.csv",
    lgnd_aef_csv: str | Path = "data/reference/spatial_context/sample_lgnd_aef_features.csv",
    output_dir: str | Path = "outputs/experiments/v2_full",
    handcrafted_cache: str | Path = "outputs/features/pre_image_handcrafted_features.csv",
    pre_embedding_cache: str | Path = "outputs/features/pre_image_deep_embeddings.csv",
    post_embedding_cache: str | Path = "outputs/features/post_image_deep_embeddings.csv",
    backbone: str = "dinov2_vitb14",
    n_splits: int = 5,
    seed: int = 13,
) -> dict:
    run_dir = Path(output_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(manifest_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    splits = pd.read_csv(splits_csv, dtype=str, keep_default_na=False)
    environmental = pd.read_csv(environmental_csv, dtype=str, keep_default_na=False)
    hazard = pd.read_csv(hazard_csv, dtype=str, keep_default_na=False)
    semantic_labels = pd.read_csv(semantic_labels_csv)

    data = manifest.merge(
        splits[["sample_id", "spatial_group_id", "nearest_street_segment_id", "split"]],
        on="sample_id",
        how="inner",
    )
    data["target_human_damage_perception"] = data["target_human_damage_perception"].where(
        data["target_human_damage_perception"].ne(""),
        data["human_damage_perception"],
    )
    data = data[data["target_human_damage_perception"].isin(LABEL_ORDER)].copy().reset_index(drop=True)
    y = data["target_human_damage_perception"].to_numpy()
    groups = data["spatial_group_id"].to_numpy()

    print(f"Assembling feature sets for {len(data)} samples")
    handcrafted = align_features(
        data, extract_or_load_image_features(data, Path(data_root), Path(handcrafted_cache))
    )
    pre_deep = align_features(
        data,
        extract_image_embeddings(manifest_csv, data_root, "pre_image", pre_embedding_cache, backbone=backbone),
    )
    post_deep = align_features(
        data,
        extract_image_embeddings(manifest_csv, data_root, "post_image", post_embedding_cache, backbone=backbone),
    )
    env_features = align_features(data, tabular_features(environmental, prefix="env"))
    hazard_features = align_features(data, tabular_features(hazard, prefix="hazard"))

    feature_sets = {
        "image_handcrafted": handcrafted,
        "image_deep_pre": pre_deep,
        "environmental_nsi": env_features,
        "hazard_clean": hazard_features,
        "image_deep_env": concat_features(pre_deep, env_features),
        "image_deep_env_hazard": concat_features(pre_deep, env_features, hazard_features),
        "oracle_post_image_deep": post_deep,
    }

    alphaearth_path = Path(alphaearth_csv)
    if alphaearth_path.exists():
        alphaearth_raw = pd.read_csv(alphaearth_path, dtype=str, keep_default_na=False)
        alphaearth_features = align_features(data, tabular_features(alphaearth_raw, prefix="ae"))
        feature_sets["alphaearth_overhead"] = alphaearth_features
        feature_sets["image_deep_alphaearth"] = concat_features(pre_deep, alphaearth_features)
        feature_sets["image_deep_env_hazard_alphaearth"] = concat_features(
            pre_deep, env_features, hazard_features, alphaearth_features
        )
        print(f"Added AlphaEarth feature sets from {alphaearth_path}")
    else:
        print(f"AlphaEarth features not found at {alphaearth_path}; skipping those feature sets")

    lgnd_path = Path(lgnd_aef_csv)
    if lgnd_path.exists():
        lgnd_raw = pd.read_csv(lgnd_path, dtype=str, keep_default_na=False)
        lgnd_raw = lgnd_raw.drop(columns=[c for c in ["lgnd_chip_id"] if c in lgnd_raw.columns])
        lgnd_features = align_features(data, tabular_features(lgnd_raw, prefix="lgnd"))
        feature_sets["lgnd_aef_overhead"] = lgnd_features
        feature_sets["image_deep_lgnd_aef"] = concat_features(pre_deep, lgnd_features)
        feature_sets["image_deep_env_hazard_lgnd_aef"] = concat_features(
            pre_deep, env_features, hazard_features, lgnd_features
        )
        print(f"Added LGND AEF feature sets from {lgnd_path}")
    else:
        print(f"LGND AEF features not found at {lgnd_path}; skipping those feature sets")

    print("Running grouped-CV severity classification")
    cls_metrics, oof_frames = run_grouped_classification(feature_sets, y, groups, n_splits, seed)
    cls_metrics_frame = pd.DataFrame(cls_metrics)
    cls_metrics_frame.to_csv(run_dir / "classification_cv_metrics.csv", index=False)
    oof = pd.concat(oof_frames, ignore_index=True)
    oof.insert(1, "sample_id", np.tile(data["sample_id"].to_numpy(), len(oof_frames)))
    oof.to_csv(run_dir / "classification_oof_predictions.csv", index=False)

    print("Running grouped-CV multi-label damage semantics")
    multilabel_sets = {
        "image_deep_pre": pre_deep,
        "image_deep_env": concat_features(pre_deep, env_features),
    }
    if lgnd_path.exists():
        multilabel_sets["aef_overhead"] = lgnd_features
        multilabel_sets["image_deep_aef"] = concat_features(pre_deep, lgnd_features)
    if alphaearth_path.exists():
        multilabel_sets["alphaearth_overhead"] = alphaearth_features
        multilabel_sets["image_deep_alphaearth"] = concat_features(pre_deep, alphaearth_features)
    multilabel_metrics = run_multilabel(
        multilabel_sets,
        data,
        semantic_labels,
        groups,
        n_splits,
        seed,
    )
    pd.DataFrame(multilabel_metrics).to_csv(run_dir / "multilabel_semantic_metrics.csv", index=False)

    print("Running grouped-CV semantic score regression")
    regression_sets = {
        "image_deep_pre": pre_deep,
        "image_deep_env": concat_features(pre_deep, env_features),
    }
    if lgnd_path.exists():
        regression_sets["aef_overhead"] = lgnd_features
        regression_sets["image_deep_aef"] = concat_features(pre_deep, lgnd_features)
    if alphaearth_path.exists():
        regression_sets["alphaearth_overhead"] = alphaearth_features
        regression_sets["image_deep_alphaearth"] = concat_features(pre_deep, alphaearth_features)
    regression_metrics = run_deep_regression(
        regression_sets,
        data,
        groups,
        n_splits,
        seed,
    )
    pd.DataFrame(regression_metrics).to_csv(run_dir / "semantic_regression_cv_metrics.csv", index=False)

    print("Computing feature-family permutation importance")
    importance_input = [pre_deep, env_features, hazard_features]
    if lgnd_path.exists():
        importance_input.append(lgnd_features)
    if alphaearth_path.exists():
        importance_input.append(alphaearth_features)
    importance = family_importance(
        concat_features(*importance_input), y, groups, n_splits, seed
    )
    importance.to_csv(run_dir / "feature_family_importance.csv", index=False)

    print("Evaluating street-segment decision utility")
    segment_utility, segment_table = run_segment_utility(
        data, oof, env_features, model_key="image_deep_env_hazard/logistic_balanced"
    )
    pd.DataFrame(segment_utility).to_csv(run_dir / "segment_utility_metrics.csv", index=False)
    segment_table.to_csv(run_dir / "segment_risk_table.csv", index=False)

    for extra_key, suffix in [
        ("image_deep_env_hazard_alphaearth/logistic_balanced", "alphaearth_stack"),
        ("alphaearth_overhead/logistic_balanced", "alphaearth_overhead"),
    ]:
        if oof["model_key"].eq(extra_key).any():
            extra_metrics, extra_table = run_segment_utility(data, oof, env_features, model_key=extra_key)
            pd.DataFrame(extra_metrics).to_csv(
                run_dir / f"segment_utility_metrics_{suffix}.csv", index=False
            )
            extra_table.to_csv(run_dir / f"segment_risk_table_{suffix}.csv", index=False)

    summary = build_summary(
        run_dir,
        data,
        cls_metrics_frame,
        pd.DataFrame(multilabel_metrics),
        pd.DataFrame(regression_metrics),
        importance,
        pd.DataFrame(segment_utility),
    )
    (run_dir / "summary.md").write_text(summary, encoding="utf-8")

    payload = {
        "run_dir": run_dir.as_posix(),
        "sample_count": int(len(data)),
        "n_splits": n_splits,
        "backbone": backbone,
        "group_count": int(len(np.unique(groups))),
        "files": {
            "summary": (run_dir / "summary.md").as_posix(),
            "classification_cv_metrics": (run_dir / "classification_cv_metrics.csv").as_posix(),
            "classification_oof_predictions": (run_dir / "classification_oof_predictions.csv").as_posix(),
            "multilabel_semantic_metrics": (run_dir / "multilabel_semantic_metrics.csv").as_posix(),
            "semantic_regression_cv_metrics": (run_dir / "semantic_regression_cv_metrics.csv").as_posix(),
            "feature_family_importance": (run_dir / "feature_family_importance.csv").as_posix(),
            "segment_utility_metrics": (run_dir / "segment_utility_metrics.csv").as_posix(),
            "segment_risk_table": (run_dir / "segment_risk_table.csv").as_posix(),
        },
    }
    (run_dir / "run_profile.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def classification_models(seed: int) -> dict:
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
                n_estimators=400,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    }


def run_grouped_classification(
    feature_sets: dict[str, pd.DataFrame],
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> tuple[list[dict], list[pd.DataFrame]]:
    from sklearn.metrics import balanced_accuracy_score, f1_score
    from sklearn.model_selection import GroupKFold

    metrics = []
    oof_frames = []
    splitter = GroupKFold(n_splits=n_splits)

    for feature_set, features in feature_sets.items():
        x = feature_matrix(features)
        for model_name, model in classification_models(seed).items():
            fold_macro, fold_balanced = [], []
            oof_pred = np.empty(len(y), dtype=object)
            oof_proba = np.zeros((len(y), len(LABEL_ORDER)), dtype=np.float64)
            for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y, groups)):
                model.fit(x[train_idx], y[train_idx])
                pred = model.predict(x[test_idx])
                oof_pred[test_idx] = pred
                proba = model.predict_proba(x[test_idx])
                class_order = list(model.classes_)
                for label_pos, label in enumerate(LABEL_ORDER):
                    oof_proba[test_idx, label_pos] = proba[:, class_order.index(label)]
                fold_macro.append(f1_score(y[test_idx], pred, labels=list(LABEL_ORDER), average="macro", zero_division=0))
                fold_balanced.append(balanced_accuracy_score(y[test_idx], pred))

            per_class = f1_score(y, oof_pred.astype(str), labels=list(LABEL_ORDER), average=None, zero_division=0)
            metrics.append(
                {
                    "task": "severity_classification",
                    "feature_set": feature_set,
                    "model": model_name,
                    "protocol": f"group_kfold_{n_splits}",
                    "macro_f1_mean": round(float(np.mean(fold_macro)), 4),
                    "macro_f1_std": round(float(np.std(fold_macro)), 4),
                    "balanced_accuracy_mean": round(float(np.mean(fold_balanced)), 4),
                    "balanced_accuracy_std": round(float(np.std(fold_balanced)), 4),
                    "oof_macro_f1": round(
                        float(f1_score(y, oof_pred.astype(str), labels=list(LABEL_ORDER), average="macro", zero_division=0)), 4
                    ),
                    **{f"oof_f1_{label}": round(float(score), 4) for label, score in zip(LABEL_ORDER, per_class)},
                }
            )
            frame = pd.DataFrame(
                {
                    "model_key": f"{feature_set}/{model_name}",
                    "actual": y,
                    "predicted": oof_pred.astype(str),
                }
            )
            for label_pos, label in enumerate(LABEL_ORDER):
                frame[f"proba_{label}"] = oof_proba[:, label_pos]
            oof_frames.append(frame)
            print(
                f"  {feature_set}/{model_name}: macro-F1 {np.mean(fold_macro):.4f}±{np.std(fold_macro):.4f}"
            )
    return metrics, oof_frames


def run_multilabel(
    feature_sets: dict[str, pd.DataFrame],
    data: pd.DataFrame,
    semantic_labels: pd.DataFrame,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[dict]:
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    labels = data[["sample_id"]].merge(semantic_labels, on="sample_id", how="left")
    splitter = GroupKFold(n_splits=n_splits)
    metrics = []

    for feature_set, features in feature_sets.items():
        x = feature_matrix(features)
        for category in DAMAGE_CATEGORIES:
            for source in ("human", "any"):
                y = labels[f"{category}_{source}"].fillna(0).to_numpy(dtype=int)
                if y.sum() < n_splits or y.sum() > len(y) - n_splits:
                    continue
                oof_proba = np.zeros(len(y))
                for train_idx, test_idx in splitter.split(x, y, groups):
                    model = make_pipeline(
                        SimpleImputer(strategy="median"),
                        StandardScaler(),
                        LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed),
                    )
                    model.fit(x[train_idx], y[train_idx])
                    positive = list(model.classes_).index(1)
                    oof_proba[test_idx] = model.predict_proba(x[test_idx])[:, positive]
                pred = (oof_proba >= 0.5).astype(int)
                metrics.append(
                    {
                        "task": "damage_semantic_multilabel",
                        "feature_set": feature_set,
                        "category": category,
                        "label_source": source,
                        "prevalence": round(float(y.mean()), 4),
                        "oof_f1": round(float(f1_score(y, pred, zero_division=0)), 4),
                        "oof_average_precision": round(float(average_precision_score(y, oof_proba)), 4),
                        "oof_roc_auc": round(float(roc_auc_score(y, oof_proba)), 4),
                    }
                )
        print(f"  multilabel done: {feature_set}")
    return metrics


def run_deep_regression(
    feature_sets: dict[str, pd.DataFrame],
    data: pd.DataFrame,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[dict]:
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import RidgeCV
    from sklearn.metrics import mean_absolute_error, r2_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    splitter = GroupKFold(n_splits=n_splits)
    metrics = []
    models = {
        "ridge": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            RidgeCV(alphas=np.logspace(-2, 3, 12)),
        ),
        "random_forest": lambda: make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1),
        ),
    }

    for feature_set, features in feature_sets.items():
        x = feature_matrix(features)
        for target in SEMANTIC_TARGETS:
            y = pd.to_numeric(data[target], errors="coerce").to_numpy(dtype=np.float64)
            valid = ~np.isnan(y)
            for model_name, factory in models.items():
                oof = np.full(len(y), np.nan)
                for train_idx, test_idx in splitter.split(x, y, groups):
                    train_idx = train_idx[valid[train_idx]]
                    test_idx = test_idx[valid[test_idx]]
                    model = factory()
                    model.fit(x[train_idx], y[train_idx])
                    oof[test_idx] = model.predict(x[test_idx])
                mask = valid & ~np.isnan(oof)
                metrics.append(
                    {
                        "task": "semantic_score_regression",
                        "feature_set": feature_set,
                        "target": target,
                        "model": model_name,
                        "oof_mae": round(float(mean_absolute_error(y[mask], oof[mask])), 4),
                        "oof_r2": round(float(r2_score(y[mask], oof[mask])), 4),
                    }
                )
        print(f"  regression done: {feature_set}")
    return metrics


def family_importance(
    features: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
    n_repeats: int = 5,
) -> pd.DataFrame:
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold

    columns = [column for column in features.columns if column != "sample_id"]
    family_indices = {
        family: [pos for pos, column in enumerate(columns) if column.startswith(prefixes)]
        for family, prefixes in FEATURE_FAMILIES.items()
    }
    x = feature_matrix(features)
    rng = np.random.default_rng(seed)
    splitter = GroupKFold(n_splits=n_splits)
    model = classification_models(seed)["logistic_balanced"]

    records = {family: [] for family in family_indices}
    baselines = []
    for train_idx, test_idx in splitter.split(x, y, groups):
        model.fit(x[train_idx], y[train_idx])
        base = f1_score(
            y[test_idx], model.predict(x[test_idx]), labels=list(LABEL_ORDER), average="macro", zero_division=0
        )
        baselines.append(base)
        for family, indices in family_indices.items():
            if not indices:
                continue
            drops = []
            for _ in range(n_repeats):
                permuted = x[test_idx].copy()
                shuffle = rng.permutation(len(test_idx))
                permuted[:, indices] = permuted[shuffle][:, indices]
                score = f1_score(
                    y[test_idx], model.predict(permuted), labels=list(LABEL_ORDER), average="macro", zero_division=0
                )
                drops.append(base - score)
            records[family].append(float(np.mean(drops)))

    rows = [
        {
            "family": family,
            "feature_count": len(family_indices[family]),
            "macro_f1_drop_mean": round(float(np.mean(values)), 4),
            "macro_f1_drop_std": round(float(np.std(values)), 4),
        }
        for family, values in records.items()
        if values
    ]
    frame = pd.DataFrame(rows).sort_values("macro_f1_drop_mean", ascending=False)
    frame.insert(0, "baseline_macro_f1", round(float(np.mean(baselines)), 4))
    return frame


def run_segment_utility(
    data: pd.DataFrame,
    oof: pd.DataFrame,
    env_features: pd.DataFrame,
    model_key: str,
    top_fraction: float = 0.2,
) -> tuple[list[dict], pd.DataFrame]:
    from scipy.stats import spearmanr

    subset = oof[oof["model_key"].eq(model_key)].reset_index(drop=True)
    if subset.empty:
        raise ValueError(f"No out-of-fold predictions found for {model_key}")

    table = data[["sample_id", "nearest_street_segment_id"]].copy()
    table["observed_score"] = data["target_human_damage_perception"].map(SEVERITY_SCORE)
    merged = table.merge(subset[["sample_id", "proba_mild", "proba_Moderate", "proba_Severe"]], on="sample_id")
    merged["predicted_score"] = (
        merged["proba_Moderate"] * SEVERITY_SCORE["Moderate"]
        + merged["proba_Severe"] * SEVERITY_SCORE["Severe"]
    )
    merged["elevation_m"] = pd.to_numeric(
        env_features["env_usgs_3dep_elevation_m"], errors="coerce"
    ).to_numpy()
    merged["foundation_height_ft"] = pd.to_numeric(
        env_features["env_nearest_nsi_foundation_height_ft"], errors="coerce"
    ).to_numpy()

    segments = (
        merged[merged["nearest_street_segment_id"].ne("")]
        .groupby("nearest_street_segment_id")
        .agg(
            sample_count=("sample_id", "size"),
            observed_score=("observed_score", "mean"),
            predicted_score=("predicted_score", "mean"),
            mean_elevation_m=("elevation_m", "mean"),
            mean_foundation_height_ft=("foundation_height_ft", "mean"),
        )
        .reset_index()
    )
    segments = segments[segments["sample_count"] >= 5].reset_index(drop=True)

    rankings = {
        "model_prediction": segments["predicted_score"].rank(ascending=False),
        "naive_low_elevation": segments["mean_elevation_m"].rank(ascending=True),
        "naive_low_foundation": segments["mean_foundation_height_ft"].rank(ascending=True),
    }
    observed_rank = segments["observed_score"].rank(ascending=False)
    top_k_values = sorted({5, 10, max(1, int(len(segments) * top_fraction))})

    metrics = []
    for method, rank in rankings.items():
        row = {
            "method": method,
            "segment_count": int(len(segments)),
            "spearman_priority_consistency": round(float(spearmanr(rank, observed_rank).statistic), 4),
        }
        for k in top_k_values:
            observed_top = set(observed_rank.nsmallest(k).index)
            method_top = set(rank.nsmallest(k).index)
            row[f"top{k}_hit_rate"] = round(len(observed_top & method_top) / k, 4)
        overlap_k = max(1, int(len(segments) * top_fraction))
        observed_hot = set(observed_rank.nsmallest(overlap_k).index)
        method_hot = set(rank.nsmallest(overlap_k).index)
        row["hotspot_jaccard_top20pct"] = round(
            len(observed_hot & method_hot) / max(1, len(observed_hot | method_hot)), 4
        )
        metrics.append(row)
    return metrics, segments


def build_summary(
    run_dir: Path,
    data: pd.DataFrame,
    classification: pd.DataFrame,
    multilabel: pd.DataFrame,
    regression: pd.DataFrame,
    importance: pd.DataFrame,
    segment_utility: pd.DataFrame,
) -> str:
    lines = [
        "# PrepStreet Experiments v2 (Grouped Spatial CV)",
        "",
        f"Run directory: `{run_dir.as_posix()}`",
        f"Samples: {len(data)}  |  Spatial groups: {data['spatial_group_id'].nunique()}",
        "",
        "## Severity Classification (GroupKFold, mean±std over folds)",
        "",
    ]
    ordered = classification.sort_values("macro_f1_mean", ascending=False)
    for _, row in ordered.iterrows():
        lines.append(
            f"- `{row['feature_set']}` / `{row['model']}`: macro-F1 {row['macro_f1_mean']}±{row['macro_f1_std']}, "
            f"balanced acc {row['balanced_accuracy_mean']}±{row['balanced_accuracy_std']}, "
            f"per-class F1 mild {row['oof_f1_mild']} / Moderate {row['oof_f1_Moderate']} / Severe {row['oof_f1_Severe']}"
        )

    lines.extend(["", "## Damage Semantic Multi-Label (human-text reference)", ""])
    human = multilabel[multilabel["label_source"].eq("human")]
    for _, row in human.sort_values(["feature_set", "oof_average_precision"], ascending=[True, False]).iterrows():
        lines.append(
            f"- `{row['feature_set']}` `{row['category']}` (prev {row['prevalence']}): "
            f"F1 {row['oof_f1']}, AP {row['oof_average_precision']}, AUC {row['oof_roc_auc']}"
        )

    lines.extend(["", "## Semantic Score Regression", ""])
    for _, row in regression.sort_values(["feature_set", "target", "oof_mae"]).iterrows():
        lines.append(
            f"- `{row['feature_set']}` `{row['target']}` `{row['model']}`: MAE {row['oof_mae']}, R2 {row['oof_r2']}"
        )

    lines.extend(["", "## Feature-Family Importance (permutation, macro-F1 drop)", ""])
    for _, row in importance.iterrows():
        lines.append(
            f"- `{row['family']}` ({row['feature_count']} cols): drop {row['macro_f1_drop_mean']}±{row['macro_f1_drop_std']}"
        )

    lines.extend(["", "## Street-Segment Decision Utility", ""])
    for _, row in segment_utility.iterrows():
        extras = ", ".join(
            f"{key} {row[key]}" for key in segment_utility.columns if key.startswith("top") or key.startswith("hotspot")
        )
        lines.append(
            f"- `{row['method']}` over {row['segment_count']} segments: "
            f"Spearman {row['spearman_priority_consistency']}, {extras}"
        )
    lines.append("")
    return "\n".join(lines)
