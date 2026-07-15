"""Auxiliary environmental and building-inventory features for PrepStreet."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .context import buffered_bbox, project, read_locations


NSI_STRUCTURES_URL = "https://nsi.sec.usace.army.mil/nsiapi/structures"
EPQS_URL = "https://epqs.nationalmap.gov/v1/json"
NLCD_TIME = "2023-01-01T00:00:00.000Z"
NLCD_WMS_LAYERS = {
    "nlcd_impervious_2023_pct": {
        "url": "https://dmsdata.cr.usgs.gov/geoserver/mrlc_Fractional-Impervious-Surface-Native_conus_year_data/wms",
        "layer": "Fractional-Impervious-Surface-Native_conus_year_data",
    },
    "nlcd_tree_canopy_2023_pct": {
        "url": "https://dmsdata.cr.usgs.gov/geoserver/mrlc_NLCD-Tree-Canopy-Native_conus_year_data/wms",
        "layer": "NLCD-Tree-Canopy-Native_conus_year_data",
    },
    "nlcd_land_cover_2023_code": {
        "url": "https://dmsdata.cr.usgs.gov/geoserver/mrlc_Land-Cover-Native_conus_year_data/wms",
        "layer": "Land-Cover-Native_conus_year_data",
    },
}
EARTH_RADIUS_M = 6_371_008.8
NLCD_LAND_COVER = {
    11: "Open Water",
    12: "Perennial Ice/Snow",
    21: "Developed, Open Space",
    22: "Developed, Low Intensity",
    23: "Developed, Medium Intensity",
    24: "Developed, High Intensity",
    31: "Barren Land",
    41: "Deciduous Forest",
    42: "Evergreen Forest",
    43: "Mixed Forest",
    52: "Shrub/Scrub",
    71: "Grassland/Herbaceous",
    81: "Pasture/Hay",
    82: "Cultivated Crops",
    90: "Woody Wetlands",
    95: "Emergent Herbaceous Wetlands",
}


def build_environmental_context(
    locations_csv: str | Path = "data/reference/bi_temporal_hurricane/Location.csv",
    output_dir: str | Path = "data/reference/spatial_context",
    buffer_degrees: float = 0.01,
    nsi_radius_m: float = 50.0,
    workers: int = 8,
    skip_elevation: bool = False,
    skip_nlcd: bool = False,
    metadata_out: str | Path | None = "metadata/environmental_context_profile.json",
) -> dict:
    """Fetch NSI structures and sample elevation/NLCD features at each dataset point."""

    locations = read_locations(locations_csv)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    bbox = buffered_bbox(locations, buffer_degrees)
    nsi_path = out_root / "nsi_horseshoe_beach_structures.geojson"
    if nsi_path.exists():
        nsi_payload = json.loads(nsi_path.read_text(encoding="utf-8"))
    else:
        nsi_payload = fetch_nsi_structures(bbox)
        nsi_path.write_text(json.dumps(nsi_payload, indent=2), encoding="utf-8")

    nsi_features = nsi_payload.get("features", [])
    nsi_rows = sample_nsi_features(locations, nsi_features, radius_m=nsi_radius_m)

    elevation_rows: list[dict] = []
    if not skip_elevation:
        elevation_rows = sample_elevation_features(locations, workers=workers)

    nlcd_rows: list[dict] = []
    if not skip_nlcd:
        nlcd_rows = sample_nlcd_features(locations, workers=workers)

    frame = nsi_rows
    if elevation_rows:
        frame = frame.merge(pd.DataFrame(elevation_rows), on=["sample_id", "lon", "lat"], how="left")
    if nlcd_rows:
        frame = frame.merge(pd.DataFrame(nlcd_rows), on=["sample_id", "lon", "lat"], how="left")
    if "nlcd_land_cover_2023_code" in frame.columns:
        frame["nlcd_land_cover_2023_class"] = frame["nlcd_land_cover_2023_code"].map(land_cover_name)

    features_path = out_root / "sample_environmental_features.csv"
    frame.to_csv(features_path, index=False)

    profile = {
        "locations_csv": str(locations_csv),
        "output_dir": str(out_root),
        "sample_count": int(len(locations)),
        "bbox": bbox,
        "nsi_structure_count": int(len(nsi_features)),
        "nsi_radius_m": nsi_radius_m,
        "elevation_sampled": not skip_elevation,
        "nlcd_sampled": not skip_nlcd,
        "nlcd_time": NLCD_TIME,
        "sources": {
            "nsi_structures_api": NSI_STRUCTURES_URL,
            "usgs_epqs": EPQS_URL,
            "mrlc_nlcd_wms": {key: value["url"] for key, value in NLCD_WMS_LAYERS.items()},
        },
        "files": {
            "nsi_structures": nsi_path.as_posix(),
            "sample_environmental_features": features_path.as_posix(),
        },
    }
    profile_path = out_root / "environmental_context_profile.json"
    profile_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    if metadata_out:
        path = Path(metadata_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def fetch_nsi_structures(bbox: dict[str, float]) -> dict:
    ring = ",".join(
        str(value)
        for value in [
            bbox["west"],
            bbox["south"],
            bbox["east"],
            bbox["south"],
            bbox["east"],
            bbox["north"],
            bbox["west"],
            bbox["north"],
            bbox["west"],
            bbox["south"],
        ]
    )
    query = urlencode({"bbox": ring, "fmt": "fc"})
    request = Request(f"{NSI_STRUCTURES_URL}?{query}", headers={"User-Agent": "PrepStreet"})
    with urlopen(request, timeout=90) as response:
        return json.loads(response.read().decode("utf-8"))


def sample_nsi_features(locations: pd.DataFrame, features: list[dict], radius_m: float) -> pd.DataFrame:
    structures = []
    for feature in features:
        geometry = feature.get("geometry") or {}
        coords = geometry.get("coordinates") or []
        if geometry.get("type") != "Point" or len(coords) < 2:
            continue
        props = feature.get("properties") or {}
        structures.append({"lon": float(coords[0]), "lat": float(coords[1]), "properties": props})

    if not structures:
        return pd.DataFrame(
            [
                {
                    "sample_id": item["sample_id"],
                    "lon": float(item["lon"]),
                    "lat": float(item["lat"]),
                    "nearest_nsi_fd_id": "",
                    "nearest_nsi_distance_m": "",
                    "nearest_nsi_occupancy_type": "",
                    "nearest_nsi_damage_category": "",
                    "nearest_nsi_foundation_height_ft": "",
                    "nearest_nsi_ground_elev_ft": "",
                    "nearest_nsi_ground_elev_m": "",
                    "nearest_nsi_num_story": "",
                    "nearest_nsi_structure_value": "",
                    "nsi_structures_within_50m": 0,
                    "nsi_residential_structures_within_50m": 0,
                    "nsi_mean_foundation_height_ft_50m": "",
                    "nsi_mean_ground_elev_ft_50m": "",
                    "nsi_mean_static_bfe_ft_50m": "",
                    "nsi_total_structure_value_50m": "",
                }
                for _, item in locations.iterrows()
            ]
        )

    try:
        from sklearn.neighbors import BallTree
    except ImportError:
        return sample_nsi_features_bruteforce(locations, structures, radius_m)

    structure_coords = np.radians([[item["lat"], item["lon"]] for item in structures])
    location_coords = np.radians(
        [
            [float(item["lat"]), float(item["lon"])]
            for _, item in locations.iterrows()
        ]
    )
    tree = BallTree(structure_coords, metric="haversine")
    nearest_dist, nearest_idx = tree.query(location_coords, k=1)
    radius_idx, radius_dist = tree.query_radius(
        location_coords,
        r=radius_m / EARTH_RADIUS_M,
        return_distance=True,
        sort_results=True,
    )

    rows = []
    for row_pos, (_, item) in enumerate(locations.iterrows()):
        lon = float(item["lon"])
        lat = float(item["lat"])
        nearest = structures[int(nearest_idx[row_pos][0])]
        nearest_distance_m = float(nearest_dist[row_pos][0] * EARTH_RADIUS_M)
        nearby = [
            (float(dist * EARTH_RADIUS_M), structures[int(index)])
            for index, dist in zip(radius_idx[row_pos], radius_dist[row_pos])
        ]
        nearest_props = nearest["properties"]

        rows.append(
            {
                "sample_id": item["sample_id"],
                "lon": lon,
                "lat": lat,
                "nearest_nsi_fd_id": nearest_props.get("fd_id", ""),
                "nearest_nsi_distance_m": round(nearest_distance_m, 2),
                "nearest_nsi_occupancy_type": nearest_props.get("occtype", ""),
                "nearest_nsi_damage_category": nearest_props.get("st_damcat", ""),
                "nearest_nsi_foundation_height_ft": nearest_props.get("found_ht", ""),
                "nearest_nsi_ground_elev_ft": nearest_props.get("ground_elv", ""),
                "nearest_nsi_ground_elev_m": nearest_props.get("grnd_elv_m", ""),
                "nearest_nsi_num_story": nearest_props.get("num_story", ""),
                "nearest_nsi_structure_value": nearest_props.get("val_struct", ""),
                "nsi_structures_within_50m": len(nearby),
                "nsi_residential_structures_within_50m": count_matching(nearby, "st_damcat", "RES"),
                "nsi_mean_foundation_height_ft_50m": mean_prop(nearby, "found_ht"),
                "nsi_mean_ground_elev_ft_50m": mean_prop(nearby, "ground_elv"),
                "nsi_mean_static_bfe_ft_50m": mean_prop(nearby, "static_bfe", invalid={-9999}),
                "nsi_total_structure_value_50m": sum_prop(nearby, "val_struct"),
            }
        )
    return pd.DataFrame(rows)


def sample_nsi_features_bruteforce(
    locations: pd.DataFrame,
    structures: list[dict],
    radius_m: float,
) -> pd.DataFrame:
    origin_lat = float(locations["lat"].mean())
    rows = []
    for _, item in locations.iterrows():
        lon = float(item["lon"])
        lat = float(item["lat"])
        distances = [(distance_m((lon, lat), (s["lon"], s["lat"]), origin_lat), s) for s in structures]
        distances.sort(key=lambda value: value[0])
        nearest = distances[0] if distances else None
        nearby = [(dist, struct) for dist, struct in distances if dist <= radius_m]
        nearest_props = nearest[1]["properties"] if nearest else {}

        rows.append(
            {
                "sample_id": item["sample_id"],
                "lon": lon,
                "lat": lat,
                "nearest_nsi_fd_id": nearest_props.get("fd_id", ""),
                "nearest_nsi_distance_m": round(float(nearest[0]), 2) if nearest else "",
                "nearest_nsi_occupancy_type": nearest_props.get("occtype", ""),
                "nearest_nsi_damage_category": nearest_props.get("st_damcat", ""),
                "nearest_nsi_foundation_height_ft": nearest_props.get("found_ht", ""),
                "nearest_nsi_ground_elev_ft": nearest_props.get("ground_elv", ""),
                "nearest_nsi_ground_elev_m": nearest_props.get("grnd_elv_m", ""),
                "nearest_nsi_num_story": nearest_props.get("num_story", ""),
                "nearest_nsi_structure_value": nearest_props.get("val_struct", ""),
                "nsi_structures_within_50m": len(nearby),
                "nsi_residential_structures_within_50m": count_matching(nearby, "st_damcat", "RES"),
                "nsi_mean_foundation_height_ft_50m": mean_prop(nearby, "found_ht"),
                "nsi_mean_ground_elev_ft_50m": mean_prop(nearby, "ground_elv"),
                "nsi_mean_static_bfe_ft_50m": mean_prop(nearby, "static_bfe", invalid={-9999}),
                "nsi_total_structure_value_50m": sum_prop(nearby, "val_struct"),
            }
        )
    return pd.DataFrame(rows)


def sample_elevation_features(locations: pd.DataFrame, workers: int) -> list[dict]:
    unique_points = unique_location_rows(locations)
    sampled = parallel_map(unique_points, fetch_epqs_value, workers)
    by_point = {(row["lon"], row["lat"]): row for row in sampled}
    rows = []
    for _, item in locations.iterrows():
        key = (float(item["lon"]), float(item["lat"]))
        base = {"sample_id": item["sample_id"], "lon": key[0], "lat": key[1]}
        base.update(by_point.get(key, {}))
        rows.append(base)
    return rows


def sample_nlcd_features(locations: pd.DataFrame, workers: int) -> list[dict]:
    unique_points = unique_location_rows(locations)

    tasks = []
    for point in unique_points:
        for output_column, config in NLCD_WMS_LAYERS.items():
            task = dict(point)
            task["output_column"] = output_column
            task["url"] = config["url"]
            task["layer"] = config["layer"]
            tasks.append(task)

    sampled = parallel_map(tasks, fetch_nlcd_value, workers)
    values: dict[tuple[float, float], dict] = {}
    for row in sampled:
        key = (row["lon"], row["lat"])
        values.setdefault(key, {})
        values[key][row["output_column"]] = row["value"]
        values[key][f"{row['output_column']}_status"] = row["status"]

    rows = []
    for _, item in locations.iterrows():
        key = (float(item["lon"]), float(item["lat"]))
        base = {"sample_id": item["sample_id"], "lon": key[0], "lat": key[1]}
        base.update(values.get(key, {}))
        rows.append(base)
    return rows


def fetch_epqs_value(point: dict) -> dict:
    params = urlencode(
        {
            "x": point["lon"],
            "y": point["lat"],
            "units": "Meters",
            "wkid": 4326,
            "includeDate": "true",
        }
    )
    row = {"lon": point["lon"], "lat": point["lat"]}
    try:
        with urlopen(Request(f"{EPQS_URL}?{params}", headers={"User-Agent": "PrepStreet"}), timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        value = payload.get("value", "")
        row.update(
            {
                "usgs_3dep_elevation_m": safe_float(value),
                "usgs_3dep_resolution_m": payload.get("resolution", ""),
                "usgs_3dep_raster_id": payload.get("rasterId", ""),
                "usgs_3dep_acquisition_date": (payload.get("attributes") or {}).get("AcquisitionDate", ""),
                "usgs_3dep_status": "ok",
            }
        )
    except Exception as exc:
        row.update(
            {
                "usgs_3dep_elevation_m": "",
                "usgs_3dep_resolution_m": "",
                "usgs_3dep_raster_id": "",
                "usgs_3dep_acquisition_date": "",
                "usgs_3dep_status": f"failed:{type(exc).__name__}",
            }
        )
    return row


def fetch_nlcd_value(task: dict) -> dict:
    lon = float(task["lon"])
    lat = float(task["lat"])
    params = {
        "SERVICE": "WMS",
        "VERSION": "1.1.1",
        "REQUEST": "GetFeatureInfo",
        "LAYERS": task["layer"],
        "QUERY_LAYERS": task["layer"],
        "STYLES": "",
        "SRS": "EPSG:4326",
        "BBOX": f"{lon - 0.001},{lat - 0.001},{lon + 0.001},{lat + 0.001}",
        "WIDTH": "101",
        "HEIGHT": "101",
        "X": "50",
        "Y": "50",
        "INFO_FORMAT": "application/json",
        "TIME": NLCD_TIME,
        "FEATURE_COUNT": "1",
    }
    row = {
        "lon": lon,
        "lat": lat,
        "output_column": task["output_column"],
        "value": "",
        "status": "missing",
    }
    try:
        with urlopen(Request(f"{task['url']}?{urlencode(params)}", headers={"User-Agent": "PrepStreet"}), timeout=45) as response:
            payload = json.loads(response.read().decode("utf-8"))
        features = payload.get("features", [])
        if features:
            row["value"] = features[0].get("properties", {}).get("PALETTE_INDEX", "")
            row["status"] = "ok"
    except Exception as exc:
        row["status"] = f"failed:{type(exc).__name__}"
    return row


def parallel_map(items: list[dict], func, workers: int) -> list[dict]:
    if not items:
        return []
    max_workers = max(1, int(workers))
    rows = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(func, item) for item in items]
        for future in as_completed(futures):
            rows.append(future.result())
    return rows


def unique_location_rows(locations: pd.DataFrame) -> list[dict]:
    frame = locations[["lon", "lat"]].drop_duplicates().copy()
    return [{"lon": float(row["lon"]), "lat": float(row["lat"])} for _, row in frame.iterrows()]


def distance_m(point_a: tuple[float, float], point_b: tuple[float, float], origin_lat: float) -> float:
    ax, ay = project(point_a, origin_lat)
    bx, by = project(point_b, origin_lat)
    return math.hypot(ax - bx, ay - by)


def count_matching(nearby: list[tuple[float, dict]], key: str, expected_prefix: str) -> int:
    return sum(1 for _, item in nearby if str(item["properties"].get(key, "")).startswith(expected_prefix))


def mean_prop(nearby: list[tuple[float, dict]], key: str, invalid: set[float] | None = None) -> float | str:
    values = prop_values(nearby, key, invalid=invalid)
    return round(sum(values) / len(values), 4) if values else ""


def sum_prop(nearby: list[tuple[float, dict]], key: str) -> float | str:
    values = prop_values(nearby, key)
    return round(sum(values), 4) if values else ""


def prop_values(nearby: list[tuple[float, dict]], key: str, invalid: set[float] | None = None) -> list[float]:
    invalid = invalid or set()
    values = []
    for _, item in nearby:
        value = safe_float(item["properties"].get(key, ""))
        if isinstance(value, float) and value not in invalid:
            values.append(value)
    return values


def safe_float(value) -> float | str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return ""
    if math.isnan(numeric):
        return ""
    return numeric


def land_cover_name(value) -> str:
    try:
        code = int(value)
    except (TypeError, ValueError):
        return ""
    return NLCD_LAND_COVER.get(code, "")


def write_rows(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
