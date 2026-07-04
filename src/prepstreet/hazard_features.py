"""Sample-level NHC hazard feature encoding for PrepStreet."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re

import pandas as pd

from .context import read_locations
from .schema import CANONICAL_SEVERITY_TARGET_DERIVED


WIND_THRESHOLDS = (34, 50, 64)
EARTH_RADIUS_KM = 6371.0088


def build_hazard_features(
    locations_csv: str | Path = "data/reference/bi_temporal_hurricane/Location.csv",
    nhc_processed_dir: str | Path = "data/reference/nhc/AL142024/processed",
    nhc_extended_processed_dir: str | Path = "data/reference/nhc/AL142024/extended/processed",
    nhc_extended_download_dir: str | Path = "data/reference/nhc/AL142024/extended/downloads",
    output_dir: str | Path = "data/reference/modeling_features",
    metadata_out: str | Path | None = "metadata/sample_hazard_features_profile.json",
) -> dict:
    """Encode track, wind-radii, WSP, and available surge/TOA status for each sample."""

    locations = read_locations(locations_csv)
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    processed_root = Path(nhc_processed_dir)
    extended_root = Path(nhc_extended_processed_dir)
    downloads_root = Path(nhc_extended_download_dir)

    forecast_points = load_point_features(processed_root / "geojson", "forecast-5day_*_5day_pts.geojson")
    best_track_points = load_point_features(processed_root / "geojson", "best-track_*_pts.geojson")
    cone_polygons = load_polygon_features(processed_root / "geojson", "forecast-5day_*_pgn.geojson")
    radii_polygons = load_polygon_features(processed_root / "geojson", "forecast-radii_*_forecastradii.geojson")
    wsp_polygons = load_wsp_polygons(extended_root / "geojson")

    peak_surge_path = extended_root / "peak_surge_forecast_ranges.csv"
    peak_surge_rows = pd.read_csv(peak_surge_path) if peak_surge_path.exists() else pd.DataFrame()
    toa_files = list((downloads_root / "arrival-time").glob("*.grib2"))
    inundation_files = list((downloads_root / "storm-surge-inundation").glob("*"))

    rows = []
    for _, item in locations.iterrows():
        sample = {
            "sample_id": item["sample_id"],
            "lon": float(item["lon"]),
            "lat": float(item["lat"]),
            CANONICAL_SEVERITY_TARGET_DERIVED: item.get(CANONICAL_SEVERITY_TARGET_DERIVED, item.get("human_damage_perception", "")),
            "human_damage_perception": item.get("human_damage_perception", ""),
            "score": item.get("score", ""),
        }
        point = (sample["lon"], sample["lat"])
        sample.update(track_distance_features(point, forecast_points, "forecast"))
        sample.update(track_distance_features(point, best_track_points, "best_track_eval_only"))
        sample.update(cone_features(point, cone_polygons))
        sample.update(wind_radii_features(point, radii_polygons))
        sample.update(wsp_features(point, wsp_polygons))
        sample.update(availability_features(peak_surge_rows, toa_files, inundation_files))
        rows.append(sample)

    frame = pd.DataFrame(rows)
    features_path = output_root / "sample_hazard_features.csv"
    frame.to_csv(features_path, index=False)

    profile = {
        "locations_csv": str(locations_csv),
        "nhc_processed_dir": str(processed_root),
        "nhc_extended_processed_dir": str(extended_root),
        "output_dir": str(output_root),
        "sample_count": int(len(frame)),
        "forecast_point_count": len(forecast_points),
        "best_track_point_count": len(best_track_points),
        "forecast_cone_polygon_count": len(cone_polygons),
        "forecast_wind_radii_polygon_count": len(radii_polygons),
        "wsp_polygon_count": sum(len(polygons) for polygons in wsp_polygons.values()),
        "toa_grib_file_count": len(toa_files),
        "storm_surge_inundation_file_count": len(inundation_files),
        "peak_surge_rows": int(len(peak_surge_rows)),
        "files": {"sample_hazard_features": features_path.as_posix()},
        "notes": [
            "best_track_eval_only columns are retrospective and should not be used as forecast-time model inputs.",
            "TOA GRIB2 and storm-surge inundation GeoTIFF files are available but not sampled without a configured raster reader.",
            "WSP columns are contour-based upper-bound probabilities from NHC 5 km shapefiles.",
        ],
    }
    if metadata_out:
        path = Path(metadata_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    (output_root / "sample_hazard_features_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def load_point_features(root: Path, pattern: str) -> list[dict]:
    features = []
    for path in sorted(root.glob(pattern)):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for feature in payload.get("features", []):
            geometry = feature.get("geometry") or {}
            if geometry.get("type") != "Point":
                continue
            coords = geometry.get("coordinates") or []
            if len(coords) < 2:
                continue
            props = feature.get("properties") or {}
            features.append(
                {
                    "lon": float(coords[0]),
                    "lat": float(coords[1]),
                    "props": props,
                    "source_layer": path.stem,
                }
            )
    return features


def load_polygon_features(root: Path, pattern: str) -> list[dict]:
    features = []
    for path in sorted(root.glob(pattern)):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for feature in payload.get("features", []):
            geometry = feature.get("geometry") or {}
            if geometry.get("type") not in {"Polygon", "MultiPolygon"}:
                continue
            bbox = geometry_bbox(geometry)
            if not bbox:
                continue
            features.append(
                {
                    "geometry": geometry,
                    "bbox": bbox,
                    "props": feature.get("properties") or {},
                    "source_layer": path.stem,
                }
            )
    return features


def load_wsp_polygons(root: Path) -> dict[int, list[dict]]:
    grouped = {threshold: [] for threshold in WIND_THRESHOLDS}
    for threshold in WIND_THRESHOLDS:
        for path in sorted(root.glob(f"*wsp{threshold}knt*.geojson")):
            cycle = extract_cycle(path.name)
            payload = json.loads(path.read_text(encoding="utf-8"))
            for feature in payload.get("features", []):
                geometry = feature.get("geometry") or {}
                if geometry.get("type") not in {"Polygon", "MultiPolygon"}:
                    continue
                bbox = geometry_bbox(geometry)
                if not bbox:
                    continue
                props = feature.get("properties") or {}
                label = str(props.get("PERCENTAGE", ""))
                grouped[threshold].append(
                    {
                        "geometry": geometry,
                        "bbox": bbox,
                        "props": props,
                        "cycle": cycle,
                        "probability_label": label,
                        "probability_upper_pct": probability_upper(label),
                        "source_layer": path.stem,
                    }
                )
    return grouped


def track_distance_features(point: tuple[float, float], points: list[dict], prefix: str) -> dict:
    if not points:
        return {
            f"{prefix}_min_distance_km": "",
            f"{prefix}_closest_advisory": "",
            f"{prefix}_closest_tau_hr": "",
            f"{prefix}_closest_validtime": "",
            f"{prefix}_closest_maxwind_kt": "",
        }
    best = min(points, key=lambda item: haversine_km(point, (item["lon"], item["lat"])))
    props = best["props"]
    return {
        f"{prefix}_min_distance_km": round(haversine_km(point, (best["lon"], best["lat"])), 3),
        f"{prefix}_closest_advisory": props.get("ADVISNUM", props.get("ADVNUM", "")),
        f"{prefix}_closest_tau_hr": props.get("TAU", ""),
        f"{prefix}_closest_validtime": props.get("VALIDTIME", props.get("DTG", "")),
        f"{prefix}_closest_maxwind_kt": props.get("MAXWIND", props.get("INTENSITY", "")),
    }


def cone_features(point: tuple[float, float], polygons: list[dict]) -> dict:
    matches = [poly for poly in polygons if contains_point(poly, point)]
    advisories = sorted({str(poly["props"].get("ADVISNUM", "")) for poly in matches if poly["props"].get("ADVISNUM", "")})
    return {
        "forecast_cone_covered": int(bool(matches)),
        "forecast_cone_covered_count": len(matches),
        "forecast_cone_covered_advisories": ";".join(advisories[:20]),
    }


def wind_radii_features(point: tuple[float, float], polygons: list[dict]) -> dict:
    payload = {}
    for threshold in WIND_THRESHOLDS:
        matches = [
            poly
            for poly in polygons
            if int(poly["props"].get("RADII", 0) or 0) == threshold and contains_point(poly, point)
        ]
        taus = [safe_int(poly["props"].get("TAU", "")) for poly in matches]
        taus = [value for value in taus if value is not None]
        advisories = sorted({str(poly["props"].get("ADVNUM", "")) for poly in matches if poly["props"].get("ADVNUM", "")})
        payload.update(
            {
                f"forecast_radii_{threshold}kt_covered": int(bool(matches)),
                f"forecast_radii_{threshold}kt_covered_count": len(matches),
                f"forecast_radii_{threshold}kt_min_tau_hr": min(taus) if taus else "",
                f"forecast_radii_{threshold}kt_advisories": ";".join(advisories[:20]),
            }
        )
    payload["forecast_radii_max_covered_threshold_kt"] = max(
        [threshold for threshold in WIND_THRESHOLDS if payload[f"forecast_radii_{threshold}kt_covered"]],
        default="",
    )
    return payload


def wsp_features(point: tuple[float, float], grouped: dict[int, list[dict]]) -> dict:
    payload = {}
    for threshold in WIND_THRESHOLDS:
        best = None
        matches = 0
        for polygon in grouped.get(threshold, []):
            if not contains_point(polygon, point):
                continue
            matches += 1
            if best is None or polygon["probability_upper_pct"] > best["probability_upper_pct"]:
                best = polygon
        payload.update(
            {
                f"wsp_{threshold}kt_max_probability_pct": best["probability_upper_pct"] if best else "",
                f"wsp_{threshold}kt_probability_label_at_max": best["probability_label"] if best else "",
                f"wsp_{threshold}kt_cycle_at_max": best["cycle"] if best else "",
                f"wsp_{threshold}kt_contour_match_count": matches,
                f"wsp_{threshold}kt_status": "ok" if grouped.get(threshold) else "missing",
            }
        )
    return payload


def availability_features(
    peak_surge_rows: pd.DataFrame,
    toa_files: list[Path],
    inundation_files: list[Path],
) -> dict:
    return {
        "toa_grib_file_count": len(toa_files),
        "toa_sample_status": "available_not_sampled_grib2_reader_not_configured" if toa_files else "missing",
        "storm_surge_inundation_file_count": len(inundation_files),
        "storm_surge_inundation_sample_status": (
            "available_not_sampled_geotiff_reader_not_configured" if inundation_files else "missing"
        ),
        "peak_surge_forecast_row_count": int(len(peak_surge_rows)),
        "peak_surge_sample_status": (
            "available_as_advisory_text_segments_not_point_sampled" if len(peak_surge_rows) else "missing"
        ),
        "peak_surge_high_ft_max_all_segments": (
            int(peak_surge_rows["surge_high_ft"].max()) if len(peak_surge_rows) else ""
        ),
    }


def contains_point(polygon: dict, point: tuple[float, float]) -> bool:
    lon, lat = point
    west, south, east, north = polygon["bbox"]
    if lon < west or lon > east or lat < south or lat > north:
        return False
    return point_in_geometry(lon, lat, polygon["geometry"])


def geometry_bbox(geometry: dict) -> tuple[float, float, float, float] | None:
    points = []
    for ring in geometry_rings(geometry):
        for lon, lat in ring:
            if -180.0 <= lon <= 180.0:
                points.append((float(lon), float(lat)))
    if not points:
        return None
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def point_in_geometry(lon: float, lat: float, geometry: dict) -> bool:
    polygons = [geometry.get("coordinates", [])] if geometry.get("type") == "Polygon" else geometry.get("coordinates", [])
    for polygon in polygons:
        if not polygon:
            continue
        exterior = polygon[0]
        if not point_in_ring(lon, lat, exterior):
            continue
        if any(point_in_ring(lon, lat, hole) for hole in polygon[1:]):
            continue
        return True
    return False


def geometry_rings(geometry: dict) -> list[list[list[float]]]:
    if geometry.get("type") == "Polygon":
        return geometry.get("coordinates", [])
    if geometry.get("type") == "MultiPolygon":
        return [ring for polygon in geometry.get("coordinates", []) for ring in polygon]
    return []


def point_in_ring(lon: float, lat: float, ring: list[list[float]]) -> bool:
    inside = False
    if len(ring) < 3:
        return False
    xj, yj = ring[-1]
    for xi, yi in ring:
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-30) + xi):
            inside = not inside
        xj, yj = xi, yi
    return inside


def haversine_km(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    lon1, lat1 = map(math.radians, point_a)
    lon2, lat2 = map(math.radians, point_b)
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(value))


def probability_upper(label: str) -> int:
    text = str(label).strip().replace("%", "")
    if text.startswith("<"):
        return safe_int(text[1:]) or 0
    if text.startswith(">"):
        return 100
    match = re.match(r"(\d+)\s*-\s*(\d+)", text)
    if match:
        return int(match.group(2))
    return safe_int(text) or 0


def extract_cycle(filename: str) -> str:
    match = re.search(r"_(\d{10})_wsp_", f"_{filename}")
    return match.group(1) if match else ""


def safe_int(value) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
