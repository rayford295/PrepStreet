"""LGND-served AlphaEarth Foundations chip features for PrepStreet.

The LGND API serves AlphaEarth Foundations (AEF) embeddings as 320 m mean
chips ("CONUS AEF 2022"). `search-by-location` with `expand=["embedding"]`
returns the raw 64-d quantized vector, so per-sample overhead context is
available with API-key auth only - no Earth Engine authentication.

Leakage note: the served collection is calendar-year **2022**, fully
pre-Milton (landfall 2024-10). The extractor verifies the collection's
`end_date` precedes the event year and refuses otherwise.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import urllib.request
from pathlib import Path

import pandas as pd

from .context import read_locations

API_BASE = "https://embeddings.api.lgnd.ai/v1"
EVENT_YEAR = 2024
EMBEDDING_DIM = 64
DEFAULT_TENANT = "ten_019ed1c5dccc75d38ecd9cbc1e6facf8"
DEFAULT_COLLECTION = "col_019ed1c5dcd27a50bdc4f5f3ebad00db"  # CONUS AEF 2022


def _request(path: str, api_key: str, payload: dict | None = None) -> dict:
    url = f"{API_BASE}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(
        url,
        data=data,
        method="POST" if payload is not None else "GET",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def chip_bounds(chip: dict) -> tuple[str, float, float, float, float]:
    """(chip_id, min_lon, min_lat, max_lon, max_lat) from an axis-aligned chip polygon."""

    ring = chip["geometry"]["coordinates"][0]
    lons = [point[0] for point in ring]
    lats = [point[1] for point in ring]
    chip_id = chip.get("chip_id") or chip.get("id")
    return chip_id, min(lons), min(lats), max(lons), max(lats)


def assign_samples_to_chips(
    locations: pd.DataFrame, chips: list[dict]
) -> tuple[pd.Series, pd.Series]:
    """Map each sample to the chip whose bbox contains it.

    Returns (chip_id per sample, assigned mask). Chips are axis-aligned
    320 m tiles, so bbox containment is exact.
    """

    bounds = [chip_bounds(chip) for chip in chips]
    chip_ids = []
    for _, row in locations.iterrows():
        lon, lat = row["lon"], row["lat"]
        assigned = ""
        for chip_id, min_lon, min_lat, max_lon, max_lat in bounds:
            if min_lon <= lon <= max_lon and min_lat <= lat <= max_lat:
                assigned = chip_id
                break
        chip_ids.append(assigned)
    series = pd.Series(chip_ids, index=locations.index, name="lgnd_chip_id")
    return series, series.ne("")


def build_feature_frame(
    locations: pd.DataFrame,
    chip_assignment: pd.Series,
    chip_embeddings: dict[str, list[float]],
    year: int = 2022,
) -> pd.DataFrame:
    columns = [f"lgnd_aef{year}_e{index:02d}" for index in range(EMBEDDING_DIM)]
    rows = []
    for idx, row in locations.iterrows():
        chip_id = chip_assignment.loc[idx]
        embedding = chip_embeddings.get(chip_id)
        record = {"sample_id": row["sample_id"], "lgnd_chip_id": chip_id}
        for column, value in zip(columns, embedding if embedding else [None] * EMBEDDING_DIM):
            record[column] = value
        rows.append(record)
    return pd.DataFrame(rows)


def extract_lgnd_aef_features(
    locations_csv: str | Path,
    out_csv: str | Path,
    metadata_out: str | Path | None = None,
    api_key: str | None = None,
    tenant: str = DEFAULT_TENANT,
    collection: str = DEFAULT_COLLECTION,
    buffer_deg: float = 0.004,
) -> dict:
    api_key = api_key or os.environ.get("LGND_API_KEY", "")
    if not api_key:
        raise ValueError("Provide api_key or set LGND_API_KEY.")

    collection_info = _request(f"/tenants/{tenant}/collections/{collection}", api_key)
    end_year = int(str(collection_info.get("end_date", "9999"))[:4])
    if end_year >= EVENT_YEAR:
        raise ValueError(
            f"Collection '{collection_info.get('name')}' ends {collection_info.get('end_date')}, "
            f"overlapping the Milton event year {EVENT_YEAR}: refusing to use as pre-event input."
        )

    locations = read_locations(locations_csv)
    locations = locations[locations["sample_id"].ne("")].reset_index(drop=True)
    bbox = {
        "type": "Polygon",
        "coordinates": [[
            [locations["lon"].min() - buffer_deg, locations["lat"].min() - buffer_deg],
            [locations["lon"].max() + buffer_deg, locations["lat"].min() - buffer_deg],
            [locations["lon"].max() + buffer_deg, locations["lat"].max() + buffer_deg],
            [locations["lon"].min() - buffer_deg, locations["lat"].max() + buffer_deg],
            [locations["lon"].min() - buffer_deg, locations["lat"].min() - buffer_deg],
        ]],
    }
    chips = _request(
        f"/tenants/{tenant}/collections/{collection}/filter-by-geometry",
        api_key,
        {"geometry": bbox, "limit": 500},
    )["data"]

    assignment, assigned = assign_samples_to_chips(locations, chips)

    chip_embeddings: dict[str, list[float]] = {}
    used_chip_ids = sorted(set(assignment[assigned]))
    for chip in chips:
        chip_id, min_lon, min_lat, max_lon, max_lat = chip_bounds(chip)
        if chip_id not in used_chip_ids:
            continue
        result = _request(
            f"/tenants/{tenant}/collections/{collection}/search-by-location",
            api_key,
            {
                "latitude": (min_lat + max_lat) / 2.0,
                "longitude": (min_lon + max_lon) / 2.0,
                "top_k": 1,
                "expand": ["embedding"],
            },
        )["data"][0]
        if result["chip_id"] != chip_id:
            raise RuntimeError(f"Centroid lookup mismatch: expected {chip_id}, got {result['chip_id']}")
        chip_embeddings[chip_id] = result["embedding"]

    n_fallback = 0
    for idx in locations.index[~assigned]:
        row = locations.loc[idx]
        result = _request(
            f"/tenants/{tenant}/collections/{collection}/search-by-location",
            api_key,
            {"latitude": row["lat"], "longitude": row["lon"], "top_k": 1, "expand": ["embedding"]},
        )["data"]
        if result:
            chip_id = result[0]["chip_id"]
            assignment.loc[idx] = chip_id
            chip_embeddings.setdefault(chip_id, result[0]["embedding"])
            n_fallback += 1

    collection_year = int(str(collection_info.get("start_date", "2022"))[:4])
    frame = build_feature_frame(locations, assignment, chip_embeddings, year=collection_year)
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)

    profile = {
        "source": "LGND API (embeddings.api.lgnd.ai)",
        "collection_id": collection,
        "collection_name": collection_info.get("name"),
        "model": "AlphaEarth Foundations (aef), 320 m mean chips, quantized int64x64",
        "collection_dates": [collection_info.get("start_date"), collection_info.get("end_date")],
        "event_year": EVENT_YEAR,
        "leakage_check": f"collection end year {end_year} < {EVENT_YEAR}: pass",
        "n_samples": int(len(frame)),
        "n_chips_in_bbox": len(chips),
        "n_chips_used": len(chip_embeddings),
        "n_fallback_lookups": n_fallback,
        "n_unassigned": int((frame["lgnd_chip_id"] == "").sum()),
        "extracted_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "output_csv": out_path.as_posix(),
    }
    if metadata_out:
        metadata_path = Path(metadata_out)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        metadata_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile
