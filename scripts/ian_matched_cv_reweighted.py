#!/usr/bin/env python
"""Coverage-bias robustness check for the Ian matched-subset grouped CV.

The Mapillary-covered subset under-represents Severe damage (9.7% vs 28.5% in
the full Ian set). This script re-scores the OOF predictions under importance
weights w(y) = p_full(y) / p_subset(y), which simulates evaluation under the
full-set label distribution, and reports weighted macro-F1 plus the weighted
recovery ratio against the same-fold oracle. If the recovery conclusion is an
artifact of the mild-heavy subset, it should collapse here.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for root in (str(SRC_ROOT), str(SCRIPTS_ROOT)):
    if root not in sys.path:
        sys.path.insert(0, root)

import ian_mapillary_subset_validation as base  # noqa: E402


CLASS_ORDER = base.CLASS_ORDER
SUBSETS = ("matched", "good")


def weighted_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, weights: np.ndarray) -> float:
    return float(
        f1_score(y_true, y_pred, labels=list(CLASS_ORDER), average="macro", sample_weight=weights, zero_division=0)
    )


def run(args: argparse.Namespace) -> pd.DataFrame:
    data_full = base.load_ian_data(args.split_dir)
    full_shares = data_full["target"].value_counts(normalize=True)

    rows: list[dict[str, Any]] = []
    for subset in SUBSETS:
        predictions = pd.read_csv(
            args.matched_cv_dir / f"{subset}_oof_predictions.csv",
            dtype={"sample_id": str, "spatial_block_id": str},
        )
        one = predictions.drop_duplicates("sample_id")
        subset_shares = one["target"].value_counts(normalize=True)
        class_weight = {
            label: float(full_shares.get(label, 0.0) / subset_shares.get(label, np.nan))
            for label in CLASS_ORDER
        }

        for (feature_set, model), group in predictions.groupby(["feature_set", "model"]):
            y_true = group["target"].to_numpy()
            y_pred = group["oof_prediction"].to_numpy()
            weights = group["target"].map(class_weight).to_numpy()
            rows.append(
                {
                    "subset": subset,
                    "feature_set": feature_set,
                    "model": model,
                    "n_samples": int(len(group)),
                    "unweighted_macro_f1": float(
                        f1_score(y_true, y_pred, labels=list(CLASS_ORDER), average="macro", zero_division=0)
                    ),
                    "reweighted_macro_f1": weighted_macro_f1(y_true, y_pred, weights),
                }
            )

    table = pd.DataFrame(rows)
    oracle = (
        table[table["feature_set"].eq("oracle_post_image_deep")]
        .groupby("subset")[["unweighted_macro_f1", "reweighted_macro_f1"]]
        .max()
    )
    table["unweighted_share_of_oracle"] = table.apply(
        lambda r: r["unweighted_macro_f1"] / oracle.loc[r["subset"], "unweighted_macro_f1"], axis=1
    )
    table["reweighted_share_of_oracle"] = table.apply(
        lambda r: r["reweighted_macro_f1"] / oracle.loc[r["subset"], "reweighted_macro_f1"], axis=1
    )
    table = table.sort_values(["subset", "reweighted_macro_f1"], ascending=[True, False])
    table.to_csv(args.matched_cv_dir / "reweighted_metrics.csv", index=False)

    lines = [
        "# Ian Matched CV Under Full-Set Label Reweighting",
        "",
        "OOF predictions re-scored with importance weights w(y) = p_full(y) / p_subset(y)",
        "(full set: 34.2% mild / 37.3% Moderate / 28.5% Severe). `share of oracle` uses the",
        "best oracle row within each subset under the same weighting.",
        "",
        "| Subset | Feature set | Model | Macro-F1 | Reweighted | Share of oracle (rew.) |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in table.to_dict("records"):
        lines.append(
            f"| {row['subset']} | `{row['feature_set']}` | `{row['model']}` | "
            f"{row['unweighted_macro_f1']:.4f} | {row['reweighted_macro_f1']:.4f} | "
            f"{row['reweighted_share_of_oracle'] * 100:.1f}% |"
        )
    (args.matched_cv_dir / "reweighted_metrics.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return table


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "ian_hurricane_original",
    )
    parser.add_argument(
        "--matched-cv-dir",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "ian_pre_mapillary" / "matched_cv",
    )
    return parser.parse_args()


def main() -> None:
    table = run(parse_args())
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
