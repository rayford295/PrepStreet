#!/usr/bin/env python
"""Quantify coverage bias of the Ian pre-event Mapillary matched subsets.

Pre-event Mapillary imagery covers only ~22% of the Ian samples. Any claim made
on the matched subset should be read against how that subset differs from the
full set. This script compares label distribution, spatial-block coverage, and
split composition between the full Ian set and the `good`/`matched` subsets,
and writes a tracked artifact next to the matched-CV outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for root in (str(SRC_ROOT), str(SCRIPTS_ROOT)):
    if root not in sys.path:
        sys.path.insert(0, root)

import ian_mapillary_subset_validation as base  # noqa: E402


CLASS_ORDER = base.CLASS_ORDER
SCOPES = ("full", "matched", "good")


def scope_frame(data: pd.DataFrame, matches: pd.DataFrame, scope: str) -> pd.DataFrame:
    if scope == "full":
        return data
    ids = set(matches.loc[base.subset_mask(matches, scope), "sample_id"])
    return data[data["sample_id"].isin(ids)]


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = base.load_ian_data(args.split_dir)
    matches = base.load_matches(args.matches_csv)

    rows: list[dict[str, Any]] = []
    for scope in SCOPES:
        frame = scope_frame(data, matches, scope)
        shares = frame["target"].value_counts(normalize=True)
        counts = frame["target"].value_counts()
        row: dict[str, Any] = {
            "scope": scope,
            "n_samples": int(len(frame)),
            "n_spatial_blocks": int(frame["spatial_block_id"].nunique()),
        }
        for label in CLASS_ORDER:
            row[f"n_{label}"] = int(counts.get(label, 0))
            row[f"share_{label}"] = float(shares.get(label, 0.0))
        rows.append(row)
    table = pd.DataFrame(rows)

    full_shares = table.loc[table["scope"].eq("full"), [f"share_{label}" for label in CLASS_ORDER]].iloc[0]
    for label in CLASS_ORDER:
        table[f"delta_share_{label}"] = table[f"share_{label}"] - float(full_shares[f"share_{label}"])

    table_path = args.output_dir / "coverage_bias.csv"
    table.to_csv(table_path, index=False)

    lines = [
        "# Ian Mapillary Coverage Bias",
        "",
        "Label distribution of the pre-event Mapillary coverage subsets against the",
        "full Ian sample set. `delta` columns are percentage-point share differences",
        "from the full set.",
        "",
        "| Scope | n | Blocks | mild | Moderate | Severe | d(mild) | d(Mod) | d(Sev) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in table.to_dict("records"):
        lines.append(
            f"| {row['scope']} | {row['n_samples']} | {row['n_spatial_blocks']} | "
            + " | ".join(f"{row[f'share_{label}'] * 100:.1f}%" for label in CLASS_ORDER)
            + " | "
            + " | ".join(f"{row[f'delta_share_{label}'] * 100:+.1f}" for label in CLASS_ORDER)
            + " |"
        )
    summary_path = args.output_dir / "coverage_bias.md"
    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    payload = {
        "schema_version": "ian-mapillary-coverage-bias-v1",
        "files": {
            "coverage_bias_csv": base.relative_text(table_path),
            "coverage_bias_md": base.relative_text(summary_path),
        },
        "scopes": {row["scope"]: int(row["n_samples"]) for row in rows},
    }
    (args.output_dir / "coverage_bias_profile.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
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
        "--output-dir",
        type=Path,
        default=REPO_ROOT
        / "data"
        / "reference"
        / "external_validation"
        / "ian_pre_mapillary"
        / "matched_cv",
    )
    return parser.parse_args()


def main() -> None:
    print(json.dumps(run(parse_args()), indent=2))


if __name__ == "__main__":
    main()
