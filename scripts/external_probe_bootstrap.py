#!/usr/bin/env python
"""Bootstrap confidence intervals for the single-seed external AlphaEarth probes.

The Ian and Eaton headline probes are deterministic linear models reported as
single point estimates, while the post-disaster image baselines carry five-seed
uncertainty. This script closes that gap with test-set bootstrap intervals for
macro-F1: a sample-level bootstrap and a spatial-block cluster bootstrap
(resampling blocks with replacement), the latter being the defensible variant
for spatially dependent samples.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


REPO_ROOT = Path(__file__).resolve().parents[1]
EXT = REPO_ROOT / "data" / "reference" / "external_validation"


TARGETS = [
    {
        "event": "ian",
        "name": "alphaearth_overhead (full-set headline)",
        "csv": EXT / "ian_alphaearth_2021" / "predictions.csv",
        "filter": {"feature_set": "alphaearth_overhead", "model": "logistic_balanced", "split": "test"},
        "true_col": "label",
        "pred_col": "prediction",
    },
    {
        "event": "ian",
        "name": "hazard_alphaearth (non-street stack)",
        "csv": EXT / "ian_full_stack" / "nonstreet_stack" / "predictions.csv",
        "filter": {"feature_set": "hazard_alphaearth", "model": "logistic_balanced", "split": "test"},
        "true_col": "target",
        "pred_col": "prediction",
    },
    {
        "event": "eaton",
        "name": "alphaearth_overhead (study_development)",
        "csv": EXT / "eaton_alphaearth_2024" / "predictions.csv",
        "filter": {"feature_set": "alphaearth_overhead", "model": "logistic_balanced", "protocol_role": "study_development"},
        "true_col": "label",
        "pred_col": "prediction",
    },
    {
        "event": "eaton",
        "name": "alphaearth_overhead (model_validation)",
        "csv": EXT / "eaton_alphaearth_2024" / "predictions.csv",
        "filter": {"feature_set": "alphaearth_overhead", "model": "logistic_balanced", "protocol_role": "model_validation"},
        "true_col": "label",
        "pred_col": "prediction",
    },
    {
        "event": "eaton",
        "name": "alphaearth_overhead (spatial_confirmation)",
        "csv": EXT / "eaton_alphaearth_2024" / "predictions.csv",
        "filter": {"feature_set": "alphaearth_overhead", "model": "logistic_balanced", "protocol_role": "spatial_confirmation"},
        "true_col": "label",
        "pred_col": "prediction",
    },
]


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    labels = sorted(set(y_true))
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def bootstrap_ci(
    frame: pd.DataFrame,
    true_col: str,
    pred_col: str,
    *,
    n_boot: int,
    seed: int,
    cluster_col: str | None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    y_true = frame[true_col].astype(str).to_numpy()
    y_pred = frame[pred_col].astype(str).to_numpy()
    scores = []
    if cluster_col is None:
        n = len(frame)
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            scores.append(macro_f1(y_true[idx], y_pred[idx]))
    else:
        blocks = frame[cluster_col].to_numpy()
        unique_blocks = np.unique(blocks)
        block_indices = {b: np.flatnonzero(blocks == b) for b in unique_blocks}
        for _ in range(n_boot):
            sampled = rng.choice(unique_blocks, size=len(unique_blocks), replace=True)
            idx = np.concatenate([block_indices[b] for b in sampled])
            scores.append(macro_f1(y_true[idx], y_pred[idx]))
    scores = np.array(scores)
    return {
        "point": macro_f1(y_true, y_pred),
        "boot_mean": float(scores.mean()),
        "ci_low": float(np.percentile(scores, 2.5)),
        "ci_high": float(np.percentile(scores, 97.5)),
    }


def run(args: argparse.Namespace) -> pd.DataFrame:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for target in TARGETS:
        frame = pd.read_csv(target["csv"], dtype=str, keep_default_na=False)
        for column, value in target["filter"].items():
            frame = frame[frame[column].eq(value)]
        frame = frame.reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"No rows for {target['name']}")
        for scheme, cluster in (("sample", None), ("block_cluster", "spatial_block_id")):
            stats = bootstrap_ci(
                frame,
                target["true_col"],
                target["pred_col"],
                n_boot=args.n_boot,
                seed=args.seed,
                cluster_col=cluster,
            )
            rows.append(
                {
                    "event": target["event"],
                    "probe": target["name"],
                    "scheme": scheme,
                    "n_samples": int(len(frame)),
                    "n_blocks": int(frame["spatial_block_id"].nunique()),
                    "n_boot": int(args.n_boot),
                    **stats,
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "bootstrap_ci.csv", index=False)

    lines = [
        "# External Probe Bootstrap Confidence Intervals",
        "",
        f"{args.n_boot} bootstrap resamples, seed {args.seed}. `sample` resamples individual",
        "test samples; `block_cluster` resamples spatial blocks with replacement and is",
        "the defensible scheme for spatially dependent data.",
        "",
        "| Event | Probe | Scheme | n | Blocks | Macro-F1 | 95% CI |",
        "| --- | --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['event']} | {row['probe']} | {row['scheme']} | {row['n_samples']} | "
            f"{row['n_blocks']} | {row['point']:.4f} | [{row['ci_low']:.4f}, {row['ci_high']:.4f}] |"
        )
    (args.output_dir / "bootstrap_ci.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.output_dir / "run_profile.json").write_text(
        json.dumps({"schema_version": "external-probe-bootstrap-v1", "n_boot": args.n_boot, "seed": args.seed}, indent=2),
        encoding="utf-8",
    )
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--output-dir", type=Path, default=EXT / "probe_bootstrap")
    return parser.parse_args()


def main() -> None:
    table = run(parse_args())
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
