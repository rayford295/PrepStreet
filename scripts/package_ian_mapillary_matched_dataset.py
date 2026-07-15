#!/usr/bin/env python
"""Package the Ian Mapillary-matched subset as a standalone local dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
from typing import Any

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
SPLIT_NAMES = ("train", "val", "test")
LABEL_MAP = {
    "0": "mild",
    "1": "Moderate",
    "2": "Severe",
    "0_MinorDamage": "mild",
    "1_ModerateDamage": "Moderate",
    "2_SevereDamage": "Severe",
}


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
        default=Path.home()
        / "Desktop"
        / "disaster-dataset-Yifan-all"
        / "IAN_hurricane_mapillary_matched",
    )
    parser.add_argument("--overwrite-images", action="store_true")
    return parser.parse_args()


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


def load_data(split_dir: Path, matches_csv: Path) -> pd.DataFrame:
    splits = pd.concat([read_split(split_dir, split) for split in SPLIT_NAMES], ignore_index=True)
    matches = pd.read_csv(matches_csv, dtype=str, keep_default_na=False)
    matches = matches[matches["candidate_id"].astype(str).str.len().gt(0)].copy()

    keep_match_cols = [
        "sample_id",
        "candidate_id",
        "candidate_lon",
        "candidate_lat",
        "candidate_captured_at_utc",
        "candidate_compass_angle",
        "candidate_is_pano",
        "candidate_sequence",
        "distance_m",
        "heading_delta_deg",
        "match_score",
        "quality",
        "local_image_path",
    ]
    data = splits.merge(matches[keep_match_cols], on="sample_id", how="inner", validate="one_to_one")
    return data.sort_values("sample_id").reset_index(drop=True)


def copy_image(src: Path, dest: Path, *, overwrite: bool) -> None:
    if not src.is_file():
        raise FileNotFoundError(src)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not overwrite:
        return
    shutil.copy2(src, dest)


def relative_to_dataset(path: Path, dataset_dir: Path) -> str:
    return str(path.resolve().relative_to(dataset_dir.resolve())).replace("\\", "/")


def build_manifest(data: pd.DataFrame, output_dir: Path, overwrite_images: bool) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    image_root = output_dir / "images"
    for row in data.to_dict("records"):
        sample_id = str(row["sample_id"])
        pre_src = (REPO_ROOT / str(row["local_image_path"])).resolve()
        post_svi_src = Path(str(row["street_view_path"]))
        post_sat_src = Path(str(row["remote_sensing_path"]))

        pre_dest = image_root / "pre_event_mapillary" / f"{sample_id}_pre_mapillary.jpg"
        post_svi_dest = image_root / "post_event_svi" / f"{sample_id}_post_svi.png"
        post_sat_dest = image_root / "post_event_satellite" / f"{sample_id}_post_sat.png"

        copy_image(pre_src, pre_dest, overwrite=overwrite_images)
        copy_image(post_svi_src, post_svi_dest, overwrite=overwrite_images)
        copy_image(post_sat_src, post_sat_dest, overwrite=overwrite_images)

        rows.append(
            {
                "sample_id": sample_id,
                "split": row["split"],
                "label": row["label"],
                "label_name": row["label_name"],
                "target": row["target"],
                "severity": row.get("severity", row["label_name"]),
                "post_mapillary_id": row["mapillary_id"],
                "post_latitude": row["latitude"],
                "post_longitude": row["longitude"],
                "post_captured_at_utc": row["captured_at_utc"],
                "post_compass_angle_deg": row["compass_angle_deg"],
                "post_is_pano": row["is_pano"],
                "pre_mapillary_id": row["candidate_id"],
                "pre_latitude": row["candidate_lat"],
                "pre_longitude": row["candidate_lon"],
                "pre_captured_at_utc": row["candidate_captured_at_utc"],
                "pre_compass_angle_deg": row["candidate_compass_angle"],
                "pre_is_pano": row["candidate_is_pano"],
                "pre_sequence_id": row["candidate_sequence"],
                "match_quality": row["quality"],
                "match_distance_m": row["distance_m"],
                "match_heading_delta_deg": row["heading_delta_deg"],
                "match_score": row["match_score"],
                "spatial_block_id": row["spatial_block_id"],
                "tile_id": row["tile_id"],
                "sequence_id": row["sequence_id"],
                "pre_event_mapillary_path": relative_to_dataset(pre_dest, output_dir),
                "post_event_svi_path": relative_to_dataset(post_svi_dest, output_dir),
                "post_event_satellite_path": relative_to_dataset(post_sat_dest, output_dir),
                "source_position": row.get("position_source", ""),
            }
        )
    return pd.DataFrame(rows)


def write_splits(manifest: pd.DataFrame, output_dir: Path) -> None:
    split_dir = output_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLIT_NAMES:
        manifest[manifest["split"].eq(split)].to_csv(split_dir / f"{split}.csv", index=False)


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
            "target": row["target"],
            "match_quality": row["match_quality"],
            "match_distance_m": float(row["match_distance_m"]),
            "match_heading_delta_deg": to_float_or_none(row["match_heading_delta_deg"]),
            "post_mapillary_id": row["post_mapillary_id"],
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


def to_float_or_none(value: Any) -> float | None:
    try:
        text = str(value).strip()
        if not text:
            return None
        return float(text)
    except ValueError:
        return None


def build_profile(manifest: pd.DataFrame) -> dict[str, Any]:
    return {
        "schema_version": "ian-mapillary-matched-dataset-v1",
        "dataset_name": "IAN_hurricane_mapillary_matched",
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
            "post_event_svi_path",
            "post_event_satellite_path",
        ],
    }


def write_readme(output_dir: Path, profile: dict[str, Any]) -> None:
    text = f"""# IAN Hurricane Mapillary Matched Dataset

This folder packages the Hurricane Ian samples that have a pre-event Mapillary
counterpart selected before 2022-09-28.

## Contents

- `manifest.csv`: one row per matched sample with labels, split, coordinates,
  timestamps, match geometry, and relative image paths.
- `coordinates.csv`: compact coordinate table.
- `splits/train.csv`, `splits/val.csv`, `splits/test.csv`: split-specific
  manifests.
- `images/pre_event_mapillary/`: pre-event Mapillary images.
- `images/post_event_svi/`: post-disaster Ian street-view images.
- `images/post_event_satellite/`: post-disaster Ian satellite/remote images.
- `post_locations.geojson`: post-event sample points.
- `pre_post_match_lines.geojson`: line from post-event point to matched
  pre-event Mapillary point.

## Summary

| Field | Value |
| --- | ---: |
| Samples | {profile['n_samples']} |
| Train | {profile['split_counts']['train']} |
| Val | {profile['split_counts']['val']} |
| Test | {profile['split_counts']['test']} |
| Good matches | {profile['quality_counts'].get('good', 0)} |
| Usable matches | {profile['quality_counts'].get('usable', 0)} |

Coordinate columns are WGS84 longitude/latitude pairs:

- `post_longitude`, `post_latitude`
- `pre_longitude`, `pre_latitude`
"""
    (output_dir / "README.md").write_text(text, encoding="utf-8")


def run(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_data(args.split_dir, args.matches_csv)
    manifest = build_manifest(data, args.output_dir, overwrite_images=args.overwrite_images)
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
        "match_heading_delta_deg",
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
