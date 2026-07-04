"""Spatial context and derived split/risk tables for PrepStreet."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from .schema import CANONICAL_SEVERITY_TARGET_DERIVED, DEPRECATED_DEGREE_COLUMN


OVERPASS_URL = "https://overpass-api.de/api/interpreter"
CENSUS_GEOCODER_URL = "https://geocoding.geo.census.gov/geocoder/geographies/coordinates"
CENSUS_REPORTER_DATA_URL = "https://api.censusreporter.org/1.0/data/show/latest"


def build_spatial_context(
    locations_csv: str | Path = "data/reference/bi_temporal_hurricane/Location.csv",
    output_dir: str | Path = "data/reference/spatial_context",
    buffer_degrees: float = 0.01,
    building_radius_m: float = 50.0,
    metadata_out: str | Path | None = None,
) -> dict:
    """Fetch OSM/Census context and generate sample splits and segment risk tables."""

    locations = read_locations(locations_csv)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    bbox = buffered_bbox(locations, buffer_degrees)
    raw_osm_path = out_root / "overpass_horseshoe_beach.json"
    if raw_osm_path.exists():
        overpass = json.loads(raw_osm_path.read_text(encoding="utf-8"))
    else:
        overpass = fetch_overpass(bbox)
        raw_osm_path.write_text(json.dumps(overpass, indent=2), encoding="utf-8")

    feature_sets = overpass_to_feature_sets(overpass)
    buildings_path = out_root / "osm_horseshoe_beach_buildings.geojson"
    roads_path = out_root / "osm_horseshoe_beach_roads.geojson"
    water_path = out_root / "osm_horseshoe_beach_water.geojson"
    write_geojson(feature_sets["buildings"], buildings_path)
    write_geojson(feature_sets["roads"], roads_path)
    write_geojson(feature_sets["water"], water_path)

    sample_features = sample_spatial_features(
        locations,
        feature_sets["roads"],
        feature_sets["buildings"],
        feature_sets["water"],
        building_radius_m=building_radius_m,
    )
    sample_features_path = out_root / "sample_spatial_features.csv"
    sample_features.to_csv(sample_features_path, index=False)

    splits = build_spatial_splits(sample_features)
    splits_path = out_root / "spatial_splits.csv"
    splits.to_csv(splits_path, index=False)

    risk = aggregate_street_segment_risk(sample_features, feature_sets["roads"])
    risk_path = out_root / "street_segment_risk.csv"
    risk.to_csv(risk_path, index=False)

    census_payload = fetch_census_context(locations, out_root)

    profile = {
        "locations_csv": Path(locations_csv).as_posix(),
        "output_dir": str(out_root),
        "bbox": bbox,
        "sample_count": int(len(locations)),
        "building_count": len(feature_sets["buildings"]),
        "road_segment_count": len(feature_sets["roads"]),
        "water_feature_count": len(feature_sets["water"]),
        "split_counts": {str(key): int(value) for key, value in splits["split"].value_counts().items()},
        "street_segment_risk_rows": int(len(risk)),
        "census_geoid": census_payload.get("tract_geoid", ""),
        "sources": {
            "openstreetmap_overpass": OVERPASS_URL,
            "census_geocoder": CENSUS_GEOCODER_URL,
            "census_reporter_acs": CENSUS_REPORTER_DATA_URL,
        },
        "files": {
            "overpass_raw": raw_osm_path.as_posix(),
            "buildings_geojson": buildings_path.as_posix(),
            "roads_geojson": roads_path.as_posix(),
            "water_geojson": water_path.as_posix(),
            "sample_spatial_features": sample_features_path.as_posix(),
            "spatial_splits": splits_path.as_posix(),
            "street_segment_risk": risk_path.as_posix(),
            "census_geography": (out_root / "census_geography.json").as_posix(),
            "socioeconomic_context": (out_root / "socioeconomic_context.csv").as_posix(),
        },
    }
    (out_root / "spatial_context_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    if metadata_out:
        path = Path(metadata_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def read_locations(locations_csv: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(locations_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    frame = frame.copy()
    frame["sample_id"] = frame["root"].map(lambda value: Path(value).name if value else "")
    for column in ["lon", "lat", "score", "trees", "trash", "building", "water"]:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if "human_damage_perception" in frame.columns:
        frame[CANONICAL_SEVERITY_TARGET_DERIVED] = frame["human_damage_perception"]
    if "degree" in frame.columns:
        frame[DEPRECATED_DEGREE_COLUMN] = frame["degree"]
    return frame


def buffered_bbox(frame: pd.DataFrame, buffer_degrees: float) -> dict[str, float]:
    return {
        "south": float(frame["lat"].min() - buffer_degrees),
        "west": float(frame["lon"].min() - buffer_degrees),
        "north": float(frame["lat"].max() + buffer_degrees),
        "east": float(frame["lon"].max() + buffer_degrees),
    }


def fetch_overpass(bbox: dict[str, float]) -> dict:
    query = f"""
[out:json][timeout:90];
(
  way["building"]({bbox["south"]},{bbox["west"]},{bbox["north"]},{bbox["east"]});
  way["highway"]({bbox["south"]},{bbox["west"]},{bbox["north"]},{bbox["east"]});
  way["natural"~"water|wetland|coastline"]({bbox["south"]},{bbox["west"]},{bbox["north"]},{bbox["east"]});
  way["waterway"]({bbox["south"]},{bbox["west"]},{bbox["north"]},{bbox["east"]});
);
out body;
>;
out skel qt;
""".strip()
    payload = urlencode({"data": query}).encode("utf-8")
    request = Request(OVERPASS_URL, data=payload, headers={"User-Agent": "PrepStreet"}, method="POST")
    with urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def overpass_to_feature_sets(overpass: dict) -> dict[str, list[dict]]:
    nodes = {
        item["id"]: (float(item["lon"]), float(item["lat"]))
        for item in overpass.get("elements", [])
        if item.get("type") == "node" and "lon" in item and "lat" in item
    }
    sets = {"buildings": [], "roads": [], "water": []}
    for item in overpass.get("elements", []):
        if item.get("type") != "way":
            continue
        tags = item.get("tags", {})
        coords = [nodes[node_id] for node_id in item.get("nodes", []) if node_id in nodes]
        if len(coords) < 2:
            continue
        kind = feature_kind(tags)
        if not kind:
            continue
        geometry = line_or_polygon(coords, polygon=kind in {"buildings", "water"})
        feature = {
            "type": "Feature",
            "properties": {
                "osm_id": str(item["id"]),
                "name": tags.get("name", ""),
                "highway": tags.get("highway", ""),
                "building": tags.get("building", ""),
                "natural": tags.get("natural", ""),
                "waterway": tags.get("waterway", ""),
                "tags": tags,
            },
            "geometry": geometry,
        }
        sets[kind].append(feature)
    return sets


def feature_kind(tags: dict) -> str:
    if "building" in tags:
        return "buildings"
    if "highway" in tags:
        return "roads"
    if tags.get("natural") in {"water", "wetland", "coastline"} or "waterway" in tags:
        return "water"
    return ""


def line_or_polygon(coords: list[tuple[float, float]], polygon: bool) -> dict:
    if polygon:
        ring = coords if coords[0] == coords[-1] else coords + [coords[0]]
        return {"type": "Polygon", "coordinates": [[list(point) for point in ring]]}
    return {"type": "LineString", "coordinates": [list(point) for point in coords]}


def write_geojson(features: list[dict], path: Path) -> None:
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False), encoding="utf-8")


def sample_spatial_features(
    locations: pd.DataFrame,
    roads: list[dict],
    buildings: list[dict],
    water: list[dict],
    building_radius_m: float,
) -> pd.DataFrame:
    rows = []
    origin_lat = float(locations["lat"].mean())
    for _, item in locations.iterrows():
        point = (float(item["lon"]), float(item["lat"]))
        road = nearest_feature(point, roads, origin_lat)
        building = nearest_feature(point, buildings, origin_lat)
        water_feature = nearest_feature(point, water, origin_lat)
        buildings_nearby = sum(
            1 for feature in buildings if feature_distance_m(point, feature, origin_lat) <= building_radius_m
        )
        rows.append(
            {
                "sample_id": item["sample_id"],
                "lon": item["lon"],
                "lat": item["lat"],
                CANONICAL_SEVERITY_TARGET_DERIVED: item.get(CANONICAL_SEVERITY_TARGET_DERIVED, ""),
                "human_damage_perception": item.get("human_damage_perception", ""),
                DEPRECATED_DEGREE_COLUMN: item.get(DEPRECATED_DEGREE_COLUMN, ""),
                "score": item.get("score", ""),
                "trees": item.get("trees", ""),
                "trash": item.get("trash", ""),
                "building": item.get("building", ""),
                "water": item.get("water", ""),
                "nearest_street_segment_id": road["osm_id"],
                "nearest_street_name": road["name"],
                "nearest_street_highway": road["highway"],
                "nearest_street_distance_m": road["distance_m"],
                "nearest_building_id": building["osm_id"],
                "nearest_building_distance_m": building["distance_m"],
                "buildings_within_50m": buildings_nearby,
                "nearest_water_id": water_feature["osm_id"],
                "nearest_water_distance_m": water_feature["distance_m"],
            }
        )
    return pd.DataFrame(rows)


def nearest_feature(point: tuple[float, float], features: list[dict], origin_lat: float) -> dict:
    best_feature = None
    best_distance = math.inf
    for feature in features:
        distance = feature_distance_m(point, feature, origin_lat)
        if distance < best_distance:
            best_distance = distance
            best_feature = feature
    if best_feature is None:
        return {"osm_id": "", "name": "", "highway": "", "distance_m": ""}
    props = best_feature["properties"]
    return {
        "osm_id": props.get("osm_id", ""),
        "name": props.get("name", ""),
        "highway": props.get("highway", ""),
        "distance_m": round(best_distance, 2),
    }


def feature_distance_m(point: tuple[float, float], feature: dict, origin_lat: float) -> float:
    geometry = feature["geometry"]
    if geometry["type"] == "LineString":
        coords = [tuple(coord) for coord in geometry["coordinates"]]
    else:
        coords = [tuple(coord) for coord in geometry["coordinates"][0]]
    return point_to_polyline_distance_m(point, coords, origin_lat)


def point_to_polyline_distance_m(
    point: tuple[float, float],
    coords: list[tuple[float, float]],
    origin_lat: float,
) -> float:
    px, py = project(point, origin_lat)
    best = math.inf
    for start, end in zip(coords, coords[1:]):
        ax, ay = project(start, origin_lat)
        bx, by = project(end, origin_lat)
        best = min(best, point_segment_distance(px, py, ax, ay, bx, by))
    return best


def project(point: tuple[float, float], origin_lat: float) -> tuple[float, float]:
    lon, lat = point
    x = lon * 111_320.0 * math.cos(math.radians(origin_lat))
    y = lat * 110_540.0
    return x, y


def point_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    nearest_x = ax + t * dx
    nearest_y = ay + t * dy
    return math.hypot(px - nearest_x, py - nearest_y)


def build_spatial_splits(sample_features: pd.DataFrame) -> pd.DataFrame:
    frame = sample_features.copy()
    frame["spatial_group_id"] = frame.apply(
        lambda item: str(item["nearest_street_segment_id"])
        or f"grid_{round(float(item['lon']), 4)}_{round(float(item['lat']), 4)}",
        axis=1,
    )
    group_sizes = frame["spatial_group_id"].value_counts().to_dict()
    targets = {
        "train": 0.70 * len(frame),
        "val": 0.15 * len(frame),
        "test": 0.15 * len(frame),
    }
    split_counts = {key: 0 for key in targets}
    assignments = {}
    ordered_groups = sorted(
        group_sizes.items(),
        key=lambda item: (-item[1], hashlib.sha1(item[0].encode("utf-8")).hexdigest()),
    )
    for group_id, size in ordered_groups:
        split = max(targets, key=lambda key: targets[key] - split_counts[key])
        assignments[group_id] = split
        split_counts[split] += size

    rows = []
    for _, item in frame.iterrows():
        group_id = item["spatial_group_id"]
        rows.append(
            {
                "sample_id": item["sample_id"],
                "lon": item["lon"],
                "lat": item["lat"],
                "spatial_group_id": group_id,
                "nearest_street_segment_id": item["nearest_street_segment_id"],
                "split": assignments[group_id],
            }
        )
    return pd.DataFrame(rows)


def aggregate_street_segment_risk(sample_features: pd.DataFrame, roads: list[dict]) -> pd.DataFrame:
    road_props = {feature["properties"].get("osm_id", ""): feature["properties"] for feature in roads}
    rows = []
    numeric_columns = ["score", "trees", "trash", "building", "water", "nearest_street_distance_m"]
    frame = sample_features.copy()
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    for segment_id, group in frame.groupby("nearest_street_segment_id", dropna=False):
        props = road_props.get(str(segment_id), {})
        row = {
            "street_segment_id": segment_id,
            "street_name": props.get("name", ""),
            "highway": props.get("highway", ""),
            "sample_count": int(len(group)),
            "lon_mean": float(group["lon"].astype(float).mean()),
            "lat_mean": float(group["lat"].astype(float).mean()),
        }
        for column in numeric_columns:
            row[f"{column}_mean"] = round(float(group[column].mean()), 4) if group[column].notna().any() else ""
        row["score_max"] = round(float(group["score"].max()), 4) if group["score"].notna().any() else ""
        for label in ["mild", "Moderate", "Severe"]:
            label_column = (
                CANONICAL_SEVERITY_TARGET_DERIVED
                if CANONICAL_SEVERITY_TARGET_DERIVED in group.columns
                else "human_damage_perception"
            )
            row[f"human_damage_{label}_count"] = int(group[label_column].eq(label).sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["score_mean", "sample_count"], ascending=[False, False])


def fetch_census_context(locations: pd.DataFrame, output_dir: Path) -> dict:
    lon = float(locations["lon"].mean())
    lat = float(locations["lat"].mean())
    query = urlencode(
        {
            "x": lon,
            "y": lat,
            "benchmark": "Public_AR_Current",
            "vintage": "Current_Current",
            "format": "json",
        }
    )
    geocoder_url = f"{CENSUS_GEOCODER_URL}?{query}"
    with urlopen(Request(geocoder_url, headers={"User-Agent": "PrepStreet"}), timeout=30) as response:
        geography = json.loads(response.read().decode("utf-8"))
    (output_dir / "census_geography.json").write_text(json.dumps(geography, indent=2), encoding="utf-8")

    geos = geography.get("result", {}).get("geographies", {})
    tract = first_geo(geos, "Census Tracts")
    county = first_geo(geos, "Counties")
    place = first_geo(geos, "Incorporated Places")
    tract_geoid = tract.get("GEOID", "")
    row = {
        "source": "Census geocoder and Census Reporter ACS latest",
        "tract_geoid": tract_geoid,
        "tract_name": tract.get("NAME", ""),
        "state": tract.get("STATE", ""),
        "county": tract.get("COUNTY", county.get("COUNTY", "")),
        "county_name": county.get("NAME", ""),
        "place_geoid": place.get("GEOID", ""),
        "place_name": place.get("NAME", ""),
        "representative_lon": lon,
        "representative_lat": lat,
    }
    if tract_geoid:
        row.update(fetch_census_reporter_acs(tract_geoid))

    output_path = output_dir / "socioeconomic_context.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)
    return row


def first_geo(geographies: dict, key: str) -> dict:
    values = geographies.get(key, [])
    return values[0] if values else {}


def fetch_census_reporter_acs(tract_geoid: str) -> dict:
    geo_id = f"14000US{tract_geoid}"
    params = urlencode(
        {
            "table_ids": "B01003,B19013,B17001,B25001,B25003,B25044",
            "geo_ids": geo_id,
        }
    )
    url = f"{CENSUS_REPORTER_DATA_URL}?{params}"
    try:
        with urlopen(Request(url, headers={"User-Agent": "PrepStreet"}), timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        return {"acs_source_url": url, "acs_fetch_status": "failed"}

    tables = payload.get("data", {}).get(geo_id, {})
    population = estimate(tables, "B01003", "B01003001")
    median_income = estimate(tables, "B19013", "B19013001")
    poverty_total = estimate(tables, "B17001", "B17001001")
    poverty_below = estimate(tables, "B17001", "B17001002")
    housing_units = estimate(tables, "B25001", "B25001001")
    occupied_units = estimate(tables, "B25003", "B25003001")
    owner_occupied = estimate(tables, "B25003", "B25003002")
    no_vehicle = safe_sum(estimate(tables, "B25044", "B25044003"), estimate(tables, "B25044", "B25044010"))
    vehicle_total = estimate(tables, "B25044", "B25044001")

    return {
        "acs_source_url": url,
        "acs_fetch_status": "ok",
        "population_total": population,
        "median_household_income": median_income,
        "poverty_total": poverty_total,
        "poverty_below": poverty_below,
        "poverty_rate": safe_rate(poverty_below, poverty_total),
        "housing_units_total": housing_units,
        "occupied_housing_units": occupied_units,
        "owner_occupied_units": owner_occupied,
        "owner_occupied_rate": safe_rate(owner_occupied, occupied_units),
        "no_vehicle_households": no_vehicle,
        "no_vehicle_household_rate": safe_rate(no_vehicle, vehicle_total),
    }


def estimate(tables: dict, table_id: str, variable_id: str) -> float | str:
    value = tables.get(table_id, {}).get("estimate", {}).get(variable_id)
    return "" if value is None else value


def safe_sum(*values: float | str) -> float | str:
    numeric = [value for value in values if isinstance(value, (int, float))]
    return sum(numeric) if numeric else ""


def safe_rate(numerator: float | str, denominator: float | str) -> float | str:
    if not isinstance(numerator, (int, float)) or not isinstance(denominator, (int, float)) or denominator == 0:
        return ""
    return round(numerator / denominator, 4)
