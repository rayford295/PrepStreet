"""Inventory, manifest, and validation helpers for PrepStreet datasets."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from .schema import (
    CANONICAL_SEVERITY_TARGET,
    CANONICAL_SEVERITY_TARGET_DERIVED,
    DEPRECATED_DEGREE_COLUMN,
    FOLDER_LABELS,
    NUMERIC_COLUMNS,
    PAIR_FOLDERS,
)


@dataclass(frozen=True)
class PairRecord:
    """One bi-temporal sample directory."""

    sample_id: str
    folder: str
    folder_label: str
    pair_dir: Path
    pre_image: Path | None
    post_image: Path | None
    image_count: int


def resolve_metadata_csv(data_root: Path, metadata_csv: str | Path | None = None) -> Path:
    if metadata_csv is None:
        return data_root / "Location.csv"
    metadata_path = Path(metadata_csv)
    if not metadata_path.is_absolute():
        metadata_path = data_root / metadata_path
    return metadata_path


def find_year_image(pair_dir: Path, year: int | str) -> Path | None:
    suffix = f"_{year}"
    matches = [
        path
        for path in pair_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".png" and path.stem.endswith(suffix)
    ]
    if not matches:
        return None
    return sorted(matches)[0]


def iter_pair_records(
    data_root: str | Path,
    pair_folders: Iterable[str] = PAIR_FOLDERS,
    pre_year: int | str = 2023,
    post_year: int | str = 2024,
) -> list[PairRecord]:
    root = Path(data_root)
    records: list[PairRecord] = []
    for folder in pair_folders:
        folder_path = root / folder
        if not folder_path.exists():
            continue
        for pair_dir in sorted(path for path in folder_path.iterdir() if path.is_dir()):
            png_count = sum(1 for path in pair_dir.iterdir() if path.is_file() and path.suffix.lower() == ".png")
            records.append(
                PairRecord(
                    sample_id=pair_dir.name,
                    folder=folder,
                    folder_label=FOLDER_LABELS.get(folder, folder),
                    pair_dir=pair_dir,
                    pre_image=find_year_image(pair_dir, pre_year),
                    post_image=find_year_image(pair_dir, post_year),
                    image_count=png_count,
                )
            )
    return records


def _format_path(path: Path | None, data_root: Path, absolute_paths: bool) -> str:
    if path is None:
        return ""
    if absolute_paths:
        return str(path)
    return path.relative_to(data_root).as_posix()


def read_metadata(metadata_csv: str | Path) -> pd.DataFrame:
    path = Path(metadata_csv)
    if not path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {path}")
    metadata = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if "root" not in metadata.columns:
        raise ValueError("Metadata CSV must include a 'root' column with sample directory paths.")
    metadata = metadata.copy()
    metadata["sample_id"] = metadata["root"].map(lambda value: Path(value).name if value else "")
    metadata["metadata_folder"] = metadata["root"].map(lambda value: Path(value).parent.name if value else "")
    if CANONICAL_SEVERITY_TARGET in metadata.columns:
        metadata[CANONICAL_SEVERITY_TARGET_DERIVED] = metadata[CANONICAL_SEVERITY_TARGET]
    if "degree" in metadata.columns:
        metadata = metadata.rename(columns={"degree": DEPRECATED_DEGREE_COLUMN})
    metadata = metadata.rename(columns={"root": "metadata_root", "year": "metadata_year"})
    return metadata


def build_manifest(
    data_root: str | Path,
    metadata_csv: str | Path | None = None,
    absolute_paths: bool = False,
    pre_year: int | str = 2023,
    post_year: int | str = 2024,
) -> pd.DataFrame:
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Dataset root not found: {root}")

    pair_records = iter_pair_records(root, pre_year=pre_year, post_year=post_year)
    pair_rows = [
        {
            "sample_id": record.sample_id,
            "folder": record.folder,
            "folder_label": record.folder_label,
            "pair_dir": _format_path(record.pair_dir, root, absolute_paths),
            "pre_image": _format_path(record.pre_image, root, absolute_paths),
            "post_image": _format_path(record.post_image, root, absolute_paths),
            "image_count": record.image_count,
        }
        for record in pair_records
    ]
    pairs = pd.DataFrame(pair_rows)
    if pairs.empty:
        return pairs

    metadata_path = resolve_metadata_csv(root, metadata_csv)
    metadata = read_metadata(metadata_path)
    manifest = pairs.merge(metadata, on="sample_id", how="left", indicator=True)
    manifest["metadata_match"] = manifest["_merge"].eq("both")
    manifest = manifest.drop(columns=["_merge"])

    leading_columns = [
        "sample_id",
        "folder",
        "folder_label",
        "pair_dir",
        "pre_image",
        "post_image",
        "image_count",
        "metadata_match",
        CANONICAL_SEVERITY_TARGET_DERIVED,
        "human_damage_perception",
        DEPRECATED_DEGREE_COLUMN,
        "score",
        "trees",
        "trash",
        "building",
        "water",
        "lon",
        "lat",
        "metadata_year",
        "metadata_folder",
        "image_path",
        "metadata_root",
        "summary",
        "contrast",
    ]
    ordered = [column for column in leading_columns if column in manifest.columns]
    ordered += [column for column in manifest.columns if column not in ordered]
    return manifest[ordered]


def summarize_dataset(
    data_root: str | Path,
    metadata_csv: str | Path | None = None,
    image_sample_limit: int = 200,
) -> dict:
    root = Path(data_root)
    manifest = build_manifest(root, metadata_csv=metadata_csv)
    metadata_path = resolve_metadata_csv(root, metadata_csv)

    folder_summary = {}
    for folder, group in manifest.groupby("folder", dropna=False):
        folder_summary[str(folder)] = {
            "sample_dirs": int(len(group)),
            "png_files": int(group["image_count"].sum()),
            "folder_label": FOLDER_LABELS.get(str(folder), str(folder)),
        }

    distributions = {}
    for column in (
        CANONICAL_SEVERITY_TARGET_DERIVED,
        "human_damage_perception",
        DEPRECATED_DEGREE_COLUMN,
        "metadata_year",
        "folder_label",
    ):
        if column in manifest.columns:
            distributions[column] = {
                str(key): int(value)
                for key, value in manifest[column].fillna("").value_counts().sort_index().items()
            }

    numeric_ranges = {}
    for column in NUMERIC_COLUMNS:
        if column not in manifest.columns:
            continue
        values = pd.to_numeric(manifest[column], errors="coerce").dropna()
        if not values.empty:
            numeric_ranges[column] = {
                "min": float(values.min()),
                "max": float(values.max()),
                "mean": float(values.mean()),
            }

    summary = {
        "dataset": "prepstreet-bi-temporal-hurricane",
        "data_root": str(root),
        "metadata_csv": str(metadata_path),
        "samples": {
            "total_pair_directories": int(len(manifest)),
            "total_png_files": int(manifest["image_count"].sum()) if "image_count" in manifest.columns else 0,
            "metadata_rows": int(len(read_metadata(metadata_path))),
        },
        "folders": folder_summary,
        "metadata_distributions": distributions,
        "numeric_ranges": numeric_ranges,
    }

    if image_sample_limit > 0:
        summary["image_dimensions_sample"] = sample_image_dimensions(root, image_sample_limit)

    return summary


def sample_image_dimensions(data_root: str | Path, limit: int) -> dict[str, int]:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Pillow is required to inspect image dimensions.") from exc

    root = Path(data_root)
    counts: dict[str, int] = {}
    checked = 0
    for image_path in root.rglob("*.png"):
        with Image.open(image_path) as image:
            key = f"{image.width}x{image.height}"
        counts[key] = counts.get(key, 0) + 1
        checked += 1
        if checked >= limit:
            break
    return counts


def validate_dataset(
    data_root: str | Path,
    metadata_csv: str | Path | None = None,
    pre_year: int | str = 2023,
    post_year: int | str = 2024,
) -> dict:
    root = Path(data_root)
    manifest = build_manifest(root, metadata_csv=metadata_csv, pre_year=pre_year, post_year=post_year)
    metadata = read_metadata(resolve_metadata_csv(root, metadata_csv))

    local_ids = set(manifest["sample_id"]) if "sample_id" in manifest.columns else set()
    metadata_ids = set(metadata["sample_id"])
    duplicate_metadata_ids = metadata["sample_id"][metadata["sample_id"].duplicated()].unique().tolist()

    checks = {
        "total_samples": int(len(manifest)),
        "metadata_rows": int(len(metadata)),
        "missing_metadata_count": int((~manifest["metadata_match"]).sum()) if "metadata_match" in manifest.columns else 0,
        "metadata_without_local_sample_count": int(len(metadata_ids - local_ids)),
        "duplicate_metadata_id_count": int(len(duplicate_metadata_ids)),
        "missing_pre_image_count": int(manifest["pre_image"].eq("").sum()) if "pre_image" in manifest.columns else 0,
        "missing_post_image_count": int(manifest["post_image"].eq("").sum()) if "post_image" in manifest.columns else 0,
        "unexpected_png_count": int(manifest["image_count"].ne(2).sum()) if "image_count" in manifest.columns else 0,
    }

    issues = []
    if checks["missing_metadata_count"]:
        issues.append("Some local sample directories do not have matching metadata rows.")
    if checks["metadata_without_local_sample_count"]:
        issues.append("Some metadata rows do not have matching local sample directories.")
    if checks["duplicate_metadata_id_count"]:
        issues.append("Duplicate metadata sample IDs found.")
    if checks["missing_pre_image_count"]:
        issues.append(f"Some samples are missing a {pre_year} pre-disaster image.")
    if checks["missing_post_image_count"]:
        issues.append(f"Some samples are missing a {post_year} post-disaster image.")
    if checks["unexpected_png_count"]:
        issues.append("Some sample directories do not contain exactly two PNG images.")

    return {
        "valid": not issues,
        "checks": checks,
        "issues": issues,
        "duplicate_metadata_ids": duplicate_metadata_ids[:50],
        "metadata_without_local_sample_examples": sorted(metadata_ids - local_ids)[:50],
    }


def write_json(payload: dict, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(frame: pd.DataFrame, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")

