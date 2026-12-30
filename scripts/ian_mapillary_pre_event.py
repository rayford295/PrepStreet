#!/usr/bin/env python
"""Find and optionally download pre-event Mapillary images for CVIAN / Ian.

The script searches public Mapillary imagery near each post-event CVIAN
street-view sample, filters to imagery captured before Hurricane Ian's Florida
landfall window, and selects a best pre-event view by distance, heading
agreement, and recency.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
GRAPH_IMAGES_URL = "https://graph.mapillary.com/images"
FIELDS = (
    "id",
    "geometry",
    "computed_geometry",
    "compass_angle",
    "captured_at",
    "is_pano",
    "sequence",
    "thumb_1024_url",
    "thumb_2048_url",
    "thumb_original_url",
)
DEFAULT_CUTOFF = "2022-09-28T00:00:00Z"
DEFAULT_START = "2010-01-01T00:00:00Z"
EARTH_RADIUS_M = 6_371_008.8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "ian_hurricane_original",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "reference" / "external_validation" / "ian_pre_mapillary",
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=REPO_ROOT / "data" / "external" / "ian_mapillary_pre" / "images",
    )
    parser.add_argument("--access-token", default=None, help="Defaults to MAPILLARY_ACCESS_TOKEN or MLY_ACCESS_TOKEN.")
    parser.add_argument("--cutoff", default=DEFAULT_CUTOFF, help="Exclusive pre-event cutoff timestamp.")
    parser.add_argument("--start", default=DEFAULT_START, help="Earliest candidate timestamp.")
    parser.add_argument("--radius-m", type=float, default=50.0)
    parser.add_argument("--limit-per-query", type=int, default=50)
    parser.add_argument("--max-pages", type=int, default=1)
    parser.add_argument("--sleep-s", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=1, help="Parallel API workers. Defaults to serial execution.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sample-limit", type=int, default=None, help="Debug limit over sorted samples.")
    parser.add_argument("--quality-max-distance-m", type=float, default=50.0)
    parser.add_argument("--quality-max-heading-deg", type=float, default=60.0)
    return parser.parse_args()


def load_samples(split_dir: Path, sample_limit: int | None) -> pd.DataFrame:
    rows = []
    for split in ("train", "val", "test"):
        path = split_dir / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        frame = pd.read_csv(
            path,
            dtype={
                "sample_id": str,
                "mapillary_id": str,
                "spatial_block_id": str,
                "sequence_id": str,
            },
        )
        frame = frame.copy()
        frame["split"] = split
        rows.append(frame)
    data = pd.concat(rows, ignore_index=True).sort_values("sample_id").reset_index(drop=True)
    if sample_limit:
        data = data.head(sample_limit).copy()
    required = {"sample_id", "latitude", "longitude", "captured_at_utc", "compass_angle_deg", "mapillary_id"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError(f"Ian split is missing columns: {missing}")
    return data


def get_token(explicit: str | None) -> str:
    token = explicit or os.environ.get("MAPILLARY_ACCESS_TOKEN") or os.environ.get("MLY_ACCESS_TOKEN")
    if not token:
        raise RuntimeError(
            "Mapillary access token not found. Set MAPILLARY_ACCESS_TOKEN, "
            "set MLY_ACCESS_TOKEN, or pass --access-token."
        )
    return token


def request_json(url: str, *, retries: int = 4) -> dict[str, Any]:
    last_error = ""
    for attempt in range(retries):
        try:
            with urlopen(Request(url, headers={"User-Agent": "PrepStreet"}), timeout=45) as response:
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")
            last_error = f"HTTP {exc.code}: {body[:500]}"
            if exc.code == 500 and "Param radius" in body:
                raise RuntimeError(last_error) from exc
            if exc.code in {429, 500, 502, 503, 504}:
                time.sleep(2**attempt)
                continue
            raise RuntimeError(last_error) from exc
        except URLError as exc:
            last_error = str(exc)
            time.sleep(2**attempt)
    raise RuntimeError(last_error)


def search_candidates(
    *,
    token: str,
    lon: float,
    lat: float,
    radius_m: float,
    limit: int,
    start: str,
    cutoff: str,
    max_pages: int,
) -> list[dict[str, Any]]:
    params = {
        "access_token": token,
        "fields": ",".join(FIELDS),
        "limit": str(limit),
        "start_captured_at": start,
        "end_captured_at": cutoff,
    }
    if radius_m <= 50:
        params["lng"] = f"{lon}"
        params["lat"] = f"{lat}"
        params["radius"] = str(max(1, int(radius_m)))
    else:
        params["bbox"] = bbox_for_radius(lon, lat, radius_m)
    url = f"{GRAPH_IMAGES_URL}?{urlencode(params)}"
    candidates: list[dict[str, Any]] = []
    for _ in range(max_pages):
        payload = request_json(url)
        candidates.extend(payload.get("data", []))
        next_url = (payload.get("paging") or {}).get("next")
        if not next_url:
            break
        url = next_url
    return candidates


def candidate_point(candidate: dict[str, Any]) -> tuple[float, float] | None:
    geometry = candidate.get("computed_geometry") or candidate.get("geometry") or {}
    coords = geometry.get("coordinates") or []
    if len(coords) < 2:
        return None
    return float(coords[0]), float(coords[1])


def parse_captured_at(value: Any) -> dt.datetime | None:
    if value in (None, ""):
        return None
    if isinstance(value, str) and value.isdigit():
        value = int(value)
    if isinstance(value, (int, float)):
        numeric = float(value)
        if numeric > 10_000_000_000:
            numeric /= 1000.0
        return dt.datetime.fromtimestamp(numeric, tz=dt.timezone.utc)
    if isinstance(value, str):
        text = value.replace("Z", "+00:00")
        try:
            parsed = dt.datetime.fromisoformat(text)
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)
    return None


def parse_iso_timestamp(value: str) -> dt.datetime:
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def haversine_m(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    lon1, lat1 = map(math.radians, point_a)
    lon2, lat2 = map(math.radians, point_b)
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(value))


def bbox_for_radius(lon: float, lat: float, radius_m: float) -> str:
    lat_delta = radius_m / 111_320.0
    lon_delta = radius_m / (111_320.0 * max(math.cos(math.radians(lat)), 0.01))
    west = lon - lon_delta
    south = lat - lat_delta
    east = lon + lon_delta
    north = lat + lat_delta
    return f"{west:.7f},{south:.7f},{east:.7f},{north:.7f}"


def heading_delta_deg(a: float | str | None, b: float | str | None) -> float | None:
    try:
        left = float(a)
        right = float(b)
    except (TypeError, ValueError):
        return None
    delta = abs((left - right + 180.0) % 360.0 - 180.0)
    return float(delta)


def score_candidate(
    sample: pd.Series,
    candidate: dict[str, Any],
    *,
    cutoff_dt: dt.datetime,
    radius_m: float,
) -> dict[str, Any] | None:
    point = candidate_point(candidate)
    captured = parse_captured_at(candidate.get("captured_at"))
    if point is None or captured is None or captured >= cutoff_dt:
        return None
    sample_point = (float(sample["longitude"]), float(sample["latitude"]))
    distance_m = haversine_m(sample_point, point)
    if distance_m > radius_m:
        return None
    heading_delta = heading_delta_deg(sample.get("compass_angle_deg"), candidate.get("compass_angle"))
    age_days = max(0.0, (cutoff_dt - captured).total_seconds() / 86400.0)
    # Distance dominates, then view direction, then recency.
    heading_penalty = heading_delta if heading_delta is not None else 180.0
    match_score = distance_m + 0.25 * heading_penalty + 0.02 * age_days
    return {
        "candidate_id": str(candidate.get("id", "")),
        "candidate_lon": point[0],
        "candidate_lat": point[1],
        "candidate_captured_at_utc": captured.isoformat().replace("+00:00", "Z"),
        "candidate_compass_angle": candidate.get("compass_angle", ""),
        "candidate_is_pano": candidate.get("is_pano", ""),
        "candidate_sequence": candidate.get("sequence", ""),
        "distance_m": round(distance_m, 3),
        "heading_delta_deg": round(heading_delta, 3) if heading_delta is not None else "",
        "age_days_before_cutoff": round(age_days, 3),
        "match_score": round(match_score, 3),
        "thumb_1024_url": candidate.get("thumb_1024_url", ""),
        "thumb_2048_url": candidate.get("thumb_2048_url", ""),
        "thumb_original_url": candidate.get("thumb_original_url", ""),
    }


def load_existing(path: Path) -> tuple[set[str], list[dict[str, Any]]]:
    if not path.is_file():
        return set(), []
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    return {str(row["sample_id"]) for row in rows}, rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def select_best(scored: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not scored:
        return None
    return min(
        scored,
        key=lambda row: (
            float(row["match_score"]),
            float(row["distance_m"]),
            float(row["age_days_before_cutoff"]),
        ),
    )


def classify_quality(row: dict[str, Any], max_distance: float, max_heading: float) -> str:
    if not row.get("candidate_id"):
        return "missing"
    distance = float(row["distance_m"])
    heading = row.get("heading_delta_deg")
    heading_ok = heading == "" or float(heading) <= max_heading
    if distance <= max_distance and heading_ok:
        return "good"
    if distance <= max_distance * 2:
        return "usable"
    return "weak"


def image_url(row: dict[str, Any]) -> str:
    return row.get("thumb_2048_url") or row.get("thumb_1024_url") or row.get("thumb_original_url") or ""


def download_image(url: str, path: Path) -> str:
    if path.is_file() and path.stat().st_size > 0:
        return "exists"
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(Request(url, headers={"User-Agent": "PrepStreet"}), timeout=90) as response:
        path.write_bytes(response.read())
    return "downloaded"


def download_existing_match(args: argparse.Namespace, row: dict[str, Any]) -> bool:
    try:
        local_text = row.get("local_image_path", "")
        if local_text:
            local_path = Path(local_text)
            if not local_path.is_absolute():
                local_path = REPO_ROOT / local_path
        else:
            local_path = args.image_dir / f"{row['sample_id']}_{row['candidate_id']}.jpg"
        if local_path.is_file() and local_path.stat().st_size > 0:
            row["download_status"] = "exists"
            row["local_image_path"] = _relative_or_text(local_path)
            return False
        url = image_url(row)
        if not url:
            row["download_status"] = "missing_url"
            return False
        row["download_status"] = download_image(url, local_path)
        row["local_image_path"] = _relative_or_text(local_path)
        return row["download_status"] == "downloaded"
    except Exception as exc:
        row["download_status"] = f"download_error:{type(exc).__name__}"
        row["download_error"] = str(exc)[:300]
        return False


def download_existing_matches(args: argparse.Namespace, best_rows: list[dict[str, Any]]) -> int:
    rows = [row for row in best_rows if row.get("candidate_id")]
    downloaded = 0
    if args.workers <= 1:
        for done, row in enumerate(rows, start=1):
            downloaded += int(download_existing_match(args, row))
            if done % 25 == 0 or done == len(rows):
                print(f"{done}/{len(rows)} matched images checked; newly_downloaded={downloaded}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(download_existing_match, args, row) for row in rows]
            for done, future in enumerate(as_completed(futures), start=1):
                downloaded += int(future.result())
                if done % 25 == 0 or done == len(rows):
                    print(f"{done}/{len(rows)} matched images checked; newly_downloaded={downloaded}", flush=True)
    return downloaded


def process_sample(
    sample_record: dict[str, Any],
    *,
    args: argparse.Namespace,
    token: str,
    cutoff_dt: dt.datetime,
) -> tuple[dict[str, Any], list[dict[str, Any]], str | None]:
    sample = pd.Series(sample_record)
    sample_id = str(sample["sample_id"])
    lon = float(sample["longitude"])
    lat = float(sample["latitude"])
    try:
        candidates = search_candidates(
            token=token,
            lon=lon,
            lat=lat,
            radius_m=args.radius_m,
            limit=args.limit_per_query,
            start=args.start,
            cutoff=args.cutoff,
            max_pages=args.max_pages,
        )
    except Exception as exc:
        best = {
            "sample_id": sample_id,
            "split": sample["split"],
            "post_mapillary_id": sample.get("mapillary_id", ""),
            "status": f"api_error:{type(exc).__name__}",
            "error": str(exc)[:300],
        }
        return best, [], f"{sample_id}: API error {type(exc).__name__}"

    scored = []
    for candidate in candidates:
        scored_candidate = score_candidate(sample, candidate, cutoff_dt=cutoff_dt, radius_m=args.radius_m)
        if not scored_candidate:
            continue
        scored_candidate.update(
            {
                "sample_id": sample_id,
                "split": sample["split"],
                "post_mapillary_id": sample.get("mapillary_id", ""),
                "sample_lon": lon,
                "sample_lat": lat,
                "sample_compass_angle": sample.get("compass_angle_deg", ""),
                "post_captured_at_utc": sample.get("captured_at_utc", ""),
            }
        )
        scored.append(scored_candidate)

    best_match = select_best(scored)
    if best_match:
        best = dict(best_match)
        best["status"] = "matched"
        best["quality"] = classify_quality(best, args.quality_max_distance_m, args.quality_max_heading_deg)
        best["local_image_path"] = ""
    else:
        best = {
            "sample_id": sample_id,
            "split": sample["split"],
            "post_mapillary_id": sample.get("mapillary_id", ""),
            "sample_lon": lon,
            "sample_lat": lat,
            "sample_compass_angle": sample.get("compass_angle_deg", ""),
            "post_captured_at_utc": sample.get("captured_at_utc", ""),
            "status": "no_pre_event_candidate",
            "quality": "missing",
            "local_image_path": "",
        }

    if args.download and best.get("candidate_id"):
        url = image_url(best)
        if url:
            local = args.image_dir / f"{sample_id}_{best['candidate_id']}.jpg"
            best["download_status"] = download_image(url, local)
            best["local_image_path"] = _relative_or_text(local)
        else:
            best["download_status"] = "missing_url"
    if args.sleep_s:
        time.sleep(args.sleep_s)
    return best, scored, None


def run(args: argparse.Namespace) -> dict[str, Any]:
    token = get_token(args.access_token)
    samples = load_samples(args.split_dir, args.sample_limit)
    cutoff_dt = parse_iso_timestamp(args.cutoff)

    best_path = args.out_dir / "best_matches.csv"
    candidates_path = args.out_dir / "candidates.csv"
    processed, best_rows = load_existing(best_path) if args.resume else (set(), [])
    candidate_rows = list(csv.DictReader(candidates_path.open(newline="", encoding="utf-8"))) if args.resume and candidates_path.is_file() else []
    if args.resume and args.download and best_rows:
        downloaded = download_existing_matches(args, best_rows)
        if downloaded:
            write_outputs(args, best_rows, candidate_rows)
            print(f"Downloaded {downloaded} existing matched images.", flush=True)

    pending_records = [row.to_dict() for _, row in samples.iterrows() if str(row["sample_id"]) not in processed]
    total_pending = len(pending_records)
    if args.workers <= 1:
        for done, sample_record in enumerate(pending_records, start=1):
            best, scored, message = process_sample(sample_record, args=args, token=token, cutoff_dt=cutoff_dt)
            if message:
                print(message, flush=True)
            best_rows.append(best)
            candidate_rows.extend(scored)
            processed.add(str(best["sample_id"]))
            if done % 5 == 0 or done == total_pending:
                write_outputs(args, best_rows, candidate_rows)
                print_progress(done, total_pending, best_rows)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(process_sample, sample_record, args=args, token=token, cutoff_dt=cutoff_dt)
                for sample_record in pending_records
            ]
            for done, future in enumerate(as_completed(futures), start=1):
                best, scored, message = future.result()
                if message:
                    print(message, flush=True)
                best_rows.append(best)
                candidate_rows.extend(scored)
                processed.add(str(best["sample_id"]))
                if done % 25 == 0 or done == total_pending:
                    write_outputs(args, best_rows, candidate_rows)
                    print_progress(done, total_pending, best_rows)

    write_outputs(args, best_rows, candidate_rows)
    return build_profile(args, best_rows, candidate_rows)


def _relative_or_text(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def print_progress(done: int, total: int, best_rows: list[dict[str, Any]]) -> None:
    matched = sum(1 for row in best_rows if row.get("candidate_id"))
    print(f"{done}/{total} newly processed; matched={matched}", flush=True)


def write_outputs(args: argparse.Namespace, best_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]) -> None:
    # signed thumbnail links expire within weeks and are not committed
    best_fields = sorted({key for row in best_rows for key in row if not key.startswith("thumb_")})
    candidate_fields = sorted({key for row in candidate_rows for key in row})
    best_ordered = sorted(best_rows, key=lambda row: str(row.get("sample_id", "")))
    candidate_ordered = sorted(
        candidate_rows,
        key=lambda row: (str(row.get("sample_id", "")), float(row.get("match_score", 0) or 0)),
    )
    write_csv(args.out_dir / "best_matches.csv", best_ordered, best_fields)
    write_csv(args.out_dir / "candidates.csv", candidate_ordered, candidate_fields or ["sample_id"])


def build_profile(args: argparse.Namespace, best_rows: list[dict[str, Any]], candidate_rows: list[dict[str, Any]]) -> dict[str, Any]:
    matched = [row for row in best_rows if row.get("candidate_id")]
    quality_counts = pd.Series([row.get("quality", "missing") for row in best_rows]).value_counts().to_dict()
    distances = pd.to_numeric(pd.Series([row.get("distance_m", "") for row in matched]), errors="coerce")
    heading = pd.to_numeric(pd.Series([row.get("heading_delta_deg", "") for row in matched]), errors="coerce")
    profile = {
        "schema_version": "ian-mapillary-pre-event-v1",
        "cutoff": args.cutoff,
        "start": args.start,
        "radius_m": args.radius_m,
        "limit_per_query": args.limit_per_query,
        "max_pages": args.max_pages,
        "n_samples": len(best_rows),
        "n_matched": len(matched),
        "match_rate": round(len(matched) / len(best_rows), 4) if best_rows else 0.0,
        "quality_counts": {str(key): int(value) for key, value in quality_counts.items()},
        "median_distance_m": round(float(distances.median()), 3) if distances.notna().any() else None,
        "median_heading_delta_deg": round(float(heading.median()), 3) if heading.notna().any() else None,
        "n_candidates": len(candidate_rows),
        "downloaded": bool(args.download),
        "files": {
            "best_matches": _relative_or_text(args.out_dir / "best_matches.csv"),
            "candidates": _relative_or_text(args.out_dir / "candidates.csv"),
            "profile": _relative_or_text(args.out_dir / "profile.json"),
            "summary": _relative_or_text(args.out_dir / "summary.md"),
        },
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    (args.out_dir / "summary.md").write_text(build_summary(profile), encoding="utf-8")
    return profile


def build_summary(profile: dict[str, Any]) -> str:
    lines = [
        "# Ian Pre-Event Mapillary Search",
        "",
        f"Cutoff: `{profile['cutoff']}`",
        f"Radius: {profile['radius_m']} m",
        f"Samples: {profile['n_samples']}",
        f"Matched: {profile['n_matched']} ({profile['match_rate']:.1%})",
        "",
        "## Quality Counts",
        "",
        "| Quality | Count |",
        "| --- | ---: |",
    ]
    for key, value in profile["quality_counts"].items():
        lines.append(f"| {key} | {value} |")
    lines.extend(
        [
            "",
            "## Match Geometry",
            "",
            f"- Median distance: {profile['median_distance_m']} m",
            f"- Median heading delta: {profile['median_heading_delta_deg']} deg",
            "",
            "Raw image downloads, when requested, are written under `data/external/` and stay local.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    try:
        profile = run(args)
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    print(json.dumps(profile, indent=2))


if __name__ == "__main__":
    main()
