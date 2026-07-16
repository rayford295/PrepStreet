#!/usr/bin/env python
"""Package the Eaton Mapillary-matched subset as a standalone local dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_NAMES = ("model_fit", "model_validation", "spatial_confirmation")
DATASET_NAME = "EATON_wildfire_mapillary_matched"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--matches-csv",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "eaton_pre_mapillary" / "best_matches.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path.home() / "Desktop" / "disaster-dataset-Yifan-all" / DATASET_NAME,
    )
    parser.add_argument("--qualities", nargs="+", default=["good", "usable"])
    parser.add_argument("--overwrite-images", action="store_true")
    return parser.parse_args()


def load_matches(matches_csv: Path, qualities: list[str]) -> pd.DataFrame:
    matches = pd.read_csv(matches_csv, dtype=str, keep_default_na=False)
    matches = matches[matches["status"].eq("matched")].copy()
    matches = matches[matches["quality"].isin(qualities)].copy()
    if matches.empty:
        raise ValueError(f"No matched Eaton rows found in {matches_csv} for qualities={qualities}")
    return matches.sort_values("sample_id").reset_index(drop=True)


def copy_image(src: Path, dest: Path, *, overwrite: bool) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not overwrite:
        return
    shutil.copy2(src, dest)


def repo_or_absolute(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def relative_to_dataset(path: Path, dataset_dir: Path) -> str:
    return str(path.resolve().relative_to(dataset_dir.resolve())).replace("\\", "/")


def build_manifest(matches: pd.DataFrame, output_dir: Path, overwrite_images: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    image_root = output_dir / "images"
    for row in matches.to_dict("records"):
        sample_id = str(row["sample_id"])
        pre_src = repo_or_absolute(str(row["local_image_path"]))
        post_field_src = Path(str(row["post_field_image_path"]))
        post_remote_src = Path(str(row["post_remote_image_path"]))

        pre_dest = image_root / "pre_event_mapillary" / f"{sample_id}_pre_mapillary.jpg"
        post_field_dest = image_root / "post_event_field" / f"{sample_id}_post_field.jpg"
        post_remote_dest = image_root / "post_event_remote" / f"{sample_id}_post_remote.jpg"

        copy_image(pre_src, pre_dest, overwrite=overwrite_images)
        copy_image(post_field_src, post_field_dest, overwrite=overwrite_images)
        copy_image(post_remote_src, post_remote_dest, overwrite=overwrite_images)

        rows.append(
            {
                "sample_id": sample_id,
                "split": row["split"],
                "label": row["label"],
                "label_name": row["label_name"],
                "target": row["label_name"],
                "post_latitude": row["sample_lat"],
                "post_longitude": row["sample_lon"],
                "pre_mapillary_id": row["candidate_id"],
                "pre_latitude": row["candidate_lat"],
                "pre_longitude": row["candidate_lon"],
                "pre_captured_at_utc": row["candidate_captured_at_utc"],
                "pre_compass_angle_deg": row["candidate_compass_angle"],
                "pre_is_pano": row["candidate_is_pano"],
                "pre_sequence_id": row["candidate_sequence"],
                "match_quality": row["quality"],
                "match_distance_m": row["distance_m"],
                "match_score": row["match_score"],
                "age_days_before_cutoff": row["age_days_before_cutoff"],
                "spatial_block_id": row["spatial_block_id"],
                "tile_id": row["tile_id"],
                "dependency_group_id": row["dependency_group_id"],
                "pre_event_mapillary_path": relative_to_dataset(pre_dest, output_dir),
                "post_event_field_path": relative_to_dataset(post_field_dest, output_dir),
                "post_event_remote_path": relative_to_dataset(post_remote_dest, output_dir),
            }
        )
    return pd.DataFrame(rows)


def write_splits(manifest: pd.DataFrame, output_dir: Path) -> None:
    split_dir = output_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_NAMES:
        manifest[manifest["split"].eq(split)].to_csv(split_dir / f"{split}.csv", index=False)


def to_float_or_none(value: Any) -> float | None:
    try:
        text = str(value).strip()
        if not text:
            return None
        return float(text)
    except ValueError:
        return None


def write_geojson(manifest: pd.DataFrame, output_dir: Path) -> None:
    post_features = []
    line_features = []
    for row in manifest.to_dict("records"):
        post_lon = float(row["post_longitude"])
        post_lat = float(row["post_latitude"])
        pre_lon = float(row["pre_longitude"])
        pre_lat = float(row["pre_latitude"])
        props = {
            "sample_id": row["sample_id"],
            "split": row["split"],
            "label_name": row["label_name"],
            "match_quality": row["match_quality"],
            "match_distance_m": to_float_or_none(row["match_distance_m"]),
            "pre_mapillary_id": row["pre_mapillary_id"],
        }
        post_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [post_lon, post_lat]},
                "properties": props,
            }
        )
        line_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": [[post_lon, post_lat], [pre_lon, pre_lat]]},
                "properties": props,
            }
        )
    (output_dir / "post_locations.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": post_features}, indent=2),
        encoding="utf-8",
    )
    (output_dir / "pre_post_match_lines.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": line_features}, indent=2),
        encoding="utf-8",
    )


def build_profile(manifest: pd.DataFrame) -> dict[str, Any]:
    return {
        "schema_version": "eaton-mapillary-matched-dataset-v1",
        "dataset_name": DATASET_NAME,
        "n_samples": int(len(manifest)),
        "split_counts": {split: int(manifest["split"].eq(split).sum()) for split in SPLIT_NAMES},
        "label_counts": {str(key): int(value) for key, value in manifest["label_name"].value_counts().items()},
        "quality_counts": {str(key): int(value) for key, value in manifest["match_quality"].value_counts().items()},
        "coordinate_columns": [
            "post_latitude",
            "post_longitude",
            "pre_latitude",
            "pre_longitude",
        ],
        "image_columns": [
            "pre_event_mapillary_path",
            "post_event_field_path",
            "post_event_remote_path",
        ],
    }


def write_readme(output_dir: Path, profile: dict[str, Any]) -> None:
    text = f"""# Eaton Wildfire Mapillary Matched Dataset

This folder packages Eaton / Altadena wildfire samples that have a pre-event
Mapillary counterpart selected before 2025-01-07.

## Contents

- `manifest.csv`: one row per matched sample with labels, split, coordinates,
  timestamps, match geometry, and relative image paths.
- `coordinates.csv`: compact coordinate table.
- `splits/model_fit.csv`, `splits/model_validation.csv`,
  `splits/spatial_confirmation.csv`: protocol-specific manifests.
- `images/pre_event_mapillary/`: pre-event Mapillary images.
- `images/post_event_field/`: post-disaster field/street images from Eaton.
- `images/post_event_remote/`: post-disaster remote images from Eaton.
- `post_locations.geojson`: post-event sample points.
- `pre_post_match_lines.geojson`: line from post-event point to matched
  pre-event Mapillary point.

## Summary

| Field | Value |
| --- | ---: |
| Samples | {profile['n_samples']} |
| Model fit | {profile['split_counts']['model_fit']} |
| Model validation | {profile['split_counts']['model_validation']} |
| Spatial confirmation | {profile['split_counts']['spatial_confirmation']} |
| Good matches | {profile['quality_counts'].get('good', 0)} |
| Usable matches | {profile['quality_counts'].get('usable', 0)} |

Coordinate columns are WGS84 longitude/latitude pairs:

- `post_longitude`, `post_latitude`
- `pre_longitude`, `pre_latitude`
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matches = load_matches(args.matches_csv, args.qualities)
    manifest = build_manifest(matches, args.output_dir, overwrite_images=args.overwrite_images)
    manifest.to_csv(args.output_dir / "manifest.csv", index=False)
    coord_cols = [
        "sample_id",
        "split",
        "label_name",
        "target",
        "post_longitude",
        "post_latitude",
        "pre_longitude",
        "pre_latitude",
        "match_quality",
        "match_distance_m",
    ]
    manifest[coord_cols].to_csv(args.output_dir / "coordinates.csv", index=False)
    write_splits(manifest, args.output_dir)
    write_geojson(manifest, args.output_dir)
    profile = build_profile(manifest)
    profile["output_dir"] = str(args.output_dir)
    profile["files"] = {
        "manifest": "manifest.csv",
        "coordinates": "coordinates.csv",
        "profile": "dataset_profile.json",
        "readme": "README.md",
        "post_locations": "post_locations.geojson",
        "pre_post_match_lines": "pre_post_match_lines.geojson",
    }
    (args.output_dir / "dataset_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    write_readme(args.output_dir, profile)
    return profile


def main() -> None:
    try:
        profile = run(parse_args())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
