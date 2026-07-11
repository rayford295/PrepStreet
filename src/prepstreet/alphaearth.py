"""AlphaEarth Foundations satellite-embedding features for PrepStreet.

Extracts per-sample 64-dimensional annual embeddings from Google's
Satellite Embedding dataset (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`,
10 m resolution, AlphaEarth Foundations) via the Earth Engine API.

Leakage policy: Hurricane Milton made landfall in October 2024 and the
annual 2024 embedding integrates observations from the whole year,
including post-storm scenes. Extraction therefore defaults to the 2023
embedding and refuses `year >= 2024` unless `allow_event_year=True` is
passed explicitly for a clearly-labeled leakage probe.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from .context import read_locations

DATASET_ID = "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL"
EVENT_YEAR = 2024
EMBEDDING_BANDS = [f"A{index:02d}" for index in range(64)]
POINT_SCALE_M = 10


def guard_year(year: int, allow_event_year: bool = False) -> None:
    if year >= EVENT_YEAR and not allow_event_year:
        raise ValueError(
            f"Annual embedding year {year} overlaps the Hurricane Milton event year "
            f"({EVENT_YEAR}): the yearly composite integrates post-storm scenes and "
            "would leak outcome information into pre-event features. Use year<=2023, "
            "or pass allow_event_year=True only for an explicitly labeled leakage probe."
        )


def chunked(items: list, size: int) -> list[list]:
    return [items[start : start + size] for start in range(0, len(items), size)]


def feature_columns(year: int, neighborhood_m: int | None = None) -> list[str]:
    point_cols = [f"ae{year}_e{index:02d}" for index in range(64)]
    if neighborhood_m is None:
        return point_cols
    return point_cols + [f"ae{year}_nbhd{neighborhood_m}m_e{index:02d}" for index in range(64)]


def rows_from_ee_features(
    point_features: list[dict],
    neighborhood_features: list[dict],
    year: int,
    neighborhood_m: int,
) -> list[dict]:
    """Assemble output rows from Earth Engine getInfo feature dicts."""

    neighborhood_by_id = {
        feature["properties"].get("sample_id"): feature["properties"]
        for feature in neighborhood_features
    }
    rows = []
    for feature in point_features:
        props = feature["properties"]
        sample_id = props.get("sample_id")
        row: dict = {"sample_id": sample_id}
        for index, band in enumerate(EMBEDDING_BANDS):
            row[f"ae{year}_e{index:02d}"] = props.get(band)
        nbhd = neighborhood_by_id.get(sample_id, {})
        for index, band in enumerate(EMBEDDING_BANDS):
            row[f"ae{year}_nbhd{neighborhood_m}m_e{index:02d}"] = nbhd.get(band)
        rows.append(row)
    return rows


def extract_alphaearth_embeddings(
    locations_csv: str | Path,
    out_csv: str | Path,
    metadata_out: str | Path | None = None,
    year: int = 2023,
    ee_project: str | None = None,
    chunk_size: int = 400,
    neighborhood_m: int = 30,
    allow_event_year: bool = False,
) -> dict:
    """Sample the annual embedding at every PrepStreet location.

    Writes one row per sample_id with 64 point-value columns plus 64
    neighborhood-mean columns, and a metadata profile with provenance.
    """

    guard_year(year, allow_event_year)
    import ee  # lazy: extraction requires authenticated Earth Engine

    if ee_project:
        ee.Initialize(project=ee_project)
    else:
        ee.Initialize()

    locations = read_locations(locations_csv)
    locations = locations[locations["sample_id"].ne("")].reset_index(drop=True)
    image = (
        ee.ImageCollection(DATASET_ID)
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .mosaic()
        .select(EMBEDDING_BANDS)
    )

    records = locations[["sample_id", "lon", "lat"]].to_dict("records")
    all_rows: list[dict] = []
    for chunk in chunked(records, chunk_size):
        points = ee.FeatureCollection(
            [
                ee.Feature(
                    ee.Geometry.Point([record["lon"], record["lat"]]),
                    {"sample_id": record["sample_id"]},
                )
                for record in chunk
            ]
        )
        point_values = image.reduceRegions(
            collection=points, reducer=ee.Reducer.first(), scale=POINT_SCALE_M
        ).getInfo()["features"]
        buffered = points.map(lambda feature: feature.setGeometry(feature.geometry().buffer(neighborhood_m)))
        neighborhood_values = image.reduceRegions(
            collection=buffered, reducer=ee.Reducer.mean(), scale=POINT_SCALE_M
        ).getInfo()["features"]
        all_rows.extend(
            rows_from_ee_features(point_values, neighborhood_values, year, neighborhood_m)
        )

    frame = pd.DataFrame(all_rows)
    value_columns = feature_columns(year, neighborhood_m)
    n_missing = int(frame[f"ae{year}_e00"].isna().sum()) if len(frame) else 0

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)

    profile = {
        "dataset": DATASET_ID,
        "model": "AlphaEarth Foundations",
        "embedding_year": year,
        "event_year": EVENT_YEAR,
        "leakage_guard": "year<=2023 enforced" if not allow_event_year else "OVERRIDDEN (leakage probe)",
        "point_scale_m": POINT_SCALE_M,
        "neighborhood_mean_m": neighborhood_m,
        "n_samples": int(len(frame)),
        "n_missing_point_values": n_missing,
        "n_feature_columns": len(value_columns),
        "extracted_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "output_csv": out_path.as_posix(),
    }
    if metadata_out:
        metadata_path = Path(metadata_out)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile
