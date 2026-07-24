#!/usr/bin/env python
"""Block-level inspection-priority ranking for Ian (RQ3 cross-event check).

Milton established that OOF expected-severity scores aggregated to street
segments rank inspection priorities (Spearman rho = 0.79). This script repeats
the design on Hurricane Ian: OOF class probabilities from the matched-subset
grouped CV are converted to expected severity, averaged per spatial block
(blocks with >= 5 samples), and compared with observed mean severity via
Spearman rank correlation, top-k hit rates, and top-20% hotspot Jaccard. A
naive low-elevation heuristic (rank ascending by mean USGS 3DEP elevation) is
included as the same baseline used on Milton.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


REPO_ROOT = Path(__file__).resolve().parents[1]
EXT = REPO_ROOT / "data" / "reference" / "external_validation"

CLASS_VALUE = {"mild": 0.0, "Moderate": 1.0, "Severe": 2.0}
SUBSETS = ("matched", "good")


def ranking_metrics(block_frame: pd.DataFrame, score_col: str) -> dict[str, Any]:
    observed = block_frame["observed_mean"].to_numpy()
    predicted = block_frame[score_col].to_numpy()
    rho = spearmanr(observed, predicted).statistic
    n = len(block_frame)
    obs_order = block_frame.sort_values("observed_mean", ascending=False).index
    pred_order = block_frame.sort_values(score_col, ascending=False).index
    out: dict[str, Any] = {"spearman_rho": float(rho), "n_blocks": int(n)}
    for k in (5, 10):
        k_eff = min(k, n)
        out[f"top{k}_hit"] = float(len(set(obs_order[:k_eff]) & set(pred_order[:k_eff])) / k_eff)
    k20 = max(1, int(round(0.2 * n)))
    top_obs, top_pred = set(obs_order[:k20]), set(pred_order[:k20])
    out["hotspot_jaccard_top20"] = float(len(top_obs & top_pred) / len(top_obs | top_pred))
    return out


def run(args: argparse.Namespace) -> pd.DataFrame:
    env = pd.read_csv(args.environmental_csv, dtype={"sample_id": str})
    elevation = env.set_index("sample_id")["usgs_3dep_elevation_m"]

    rows: list[dict[str, Any]] = []
    for subset in SUBSETS:
        predictions = pd.read_csv(
            args.matched_cv_dir / f"{subset}_oof_predictions.csv",
            dtype={"sample_id": str, "spatial_block_id": str},
        )
        predictions["observed"] = predictions["target"].map(CLASS_VALUE)
        predictions["expected_severity"] = (
            predictions["oof_prob_Moderate"] + 2.0 * predictions["oof_prob_Severe"]
        )
        predictions["elevation_m"] = predictions["sample_id"].map(elevation)

        for (feature_set, model), group in predictions.groupby(["feature_set", "model"]):
            blocks = (
                group.groupby("spatial_block_id")
                .agg(
                    observed_mean=("observed", "mean"),
                    predicted_mean=("expected_severity", "mean"),
                    n_samples=("sample_id", "size"),
                )
                .query("n_samples >= @args.min_samples")
            )
            row = {"subset": subset, "ranking": feature_set, "model": model}
            row.update(ranking_metrics(blocks, "predicted_mean"))
            rows.append(row)

        one = predictions[predictions["feature_set"].eq(predictions["feature_set"].iloc[0])]
        one = one[one["model"].eq("logistic_balanced")]
        blocks = (
            one.groupby("spatial_block_id")
            .agg(
                observed_mean=("observed", "mean"),
                mean_elevation=("elevation_m", "mean"),
                n_samples=("sample_id", "size"),
            )
            .query("n_samples >= @args.min_samples")
        )
        blocks["neg_elevation"] = -blocks["mean_elevation"]
        row = {"subset": subset, "ranking": "naive_low_elevation", "model": "-"}
        row.update(ranking_metrics(blocks, "neg_elevation"))
        rows.append(row)

    table = pd.DataFrame(rows).sort_values(["subset", "spearman_rho"], ascending=[True, False])
    args.matched_cv_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.matched_cv_dir / "block_ranking.csv", index=False)

    lines = [
        "# Ian Block-Level Inspection Ranking",
        "",
        f"OOF expected severity (P[Moderate] + 2 P[Severe]) averaged per spatial block "
        f"(blocks with >= {args.min_samples} samples), compared with observed mean severity. "
        "Same design as the Milton street-segment utility analysis.",
        "",
        "| Subset | Ranking | Model | Blocks | Spearman rho | Top-5 hit | Top-10 hit | Hotspot Jaccard |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in table.to_dict("records"):
        lines.append(
            f"| {row['subset']} | `{row['ranking']}` | `{row['model']}` | {row['n_blocks']} | "
            f"{row['spearman_rho']:.4f} | {row['top5_hit']:.2f} | {row['top10_hit']:.2f} | "
            f"{row['hotspot_jaccard_top20']:.2f} |"
        )
    (args.matched_cv_dir / "block_ranking.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matched-cv-dir",
        type=Path,
        default=EXT / "ian_pre_mapillary" / "matched_cv",
    )
    parser.add_argument(
        "--environmental-csv",
        type=Path,
        default=EXT / "ian_full_stack" / "environmental_features" / "sample_environmental_features.csv",
    )
    parser.add_argument("--min-samples", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    table = run(parse_args())
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
