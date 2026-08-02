"""Address-level pre-event damage assessment (site prototype, phase 0).

Pipeline: street address -> geocode -> AlphaEarth annual embedding at the
point -> USGS elevation -> optional Google Street View panorama -> severity
probabilities from a probe trained on the Milton dataset -> JSON + Markdown
report with explicit generalization caveats.

Phase 0 deliberately predicts from AlphaEarth alone: it is the strongest
single pre-event input in Table 1 (macro-F1 0.5972, smallest fold variance)
and the only one extractable for an arbitrary coordinate without street-view
coverage or event-specific hazard products. Hazard conditioning, street-view
deep features, and post-disaster image generation are later phases; see
docs/site_assessment_design.md.

The trained probe is serialized as plain JSON (scaler statistics + logistic
coefficients) so it stays reviewable and committable under data/reference/.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from .alphaearth import EMBEDDING_BANDS, POINT_SCALE_M, guard_year
from .context import read_locations
from .environmental import EPQS_URL

CENSUS_GEOCODER_URL = "https://geocoding.geo.census.gov/geocoder/locations/onelineaddress"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
STREETVIEW_METADATA_URL = "https://maps.googleapis.com/maps/api/streetview/metadata"
STREETVIEW_IMAGE_URL = "https://maps.googleapis.com/maps/api/streetview"
USER_AGENT = "PrepStreet-site-assessment"
SEVERITY_CLASSES = ["mild", "Moderate", "Severe"]
DEFAULT_PROBE_PATH = "data/reference/site_model/site_probe_alphaearth.json"


def http_json(url: str, params: dict, timeout: int = 30) -> dict:
    request = Request(f"{url}?{urlencode(params)}", headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def geocode_address(address: str) -> dict:
    """Geocode a US street address; Census geocoder first, Nominatim fallback."""

    try:
        payload = http_json(
            CENSUS_GEOCODER_URL,
            {"address": address, "benchmark": "Public_AR_Current", "format": "json"},
        )
        matches = payload.get("result", {}).get("addressMatches", [])
        if matches:
            best = matches[0]
            return {
                "lon": float(best["coordinates"]["x"]),
                "lat": float(best["coordinates"]["y"]),
                "matched_address": best.get("matchedAddress", ""),
                "geocoder": "census",
            }
    except Exception as error:  # noqa: BLE001 - degrade to fallback geocoder
        census_error = str(error)
    else:
        census_error = "no match"

    payload = http_json(NOMINATIM_URL, {"q": address, "format": "json", "limit": 1})
    if not payload:
        raise ValueError(
            f"Address not found by Census geocoder ({census_error}) or Nominatim: {address!r}"
        )
    best = payload[0]
    return {
        "lon": float(best["lon"]),
        "lat": float(best["lat"]),
        "matched_address": best.get("display_name", ""),
        "geocoder": "nominatim",
    }


def extract_alphaearth_point(
    lon: float,
    lat: float,
    year: int = 2023,
    ee_project: str | None = None,
    neighborhood_m: int = 30,
    allow_event_year: bool = False,
) -> dict:
    """Sample the annual embedding at one coordinate.

    Returns {"point": [64 floats], "neighborhood": [64 floats], "year": year}.
    """

    guard_year(year, allow_event_year)
    import ee  # lazy: requires authenticated Earth Engine

    if ee_project:
        ee.Initialize(project=ee_project)
    else:
        ee.Initialize()

    image = (
        ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
        .mosaic()
        .select(EMBEDDING_BANDS)
    )
    point = ee.Geometry.Point([lon, lat])
    point_values = image.reduceRegion(
        reducer=ee.Reducer.first(), geometry=point, scale=POINT_SCALE_M
    ).getInfo()
    neighborhood_values = image.reduceRegion(
        reducer=ee.Reducer.mean(), geometry=point.buffer(neighborhood_m), scale=POINT_SCALE_M
    ).getInfo()
    if point_values.get(EMBEDDING_BANDS[0]) is None:
        raise ValueError(f"No AlphaEarth {year} embedding at ({lon}, {lat})")
    return {
        "point": [point_values[band] for band in EMBEDDING_BANDS],
        "neighborhood": [neighborhood_values[band] for band in EMBEDDING_BANDS],
        "year": year,
        "neighborhood_m": neighborhood_m,
    }


def fetch_elevation(lon: float, lat: float) -> float | None:
    try:
        payload = http_json(EPQS_URL, {"x": lon, "y": lat, "units": "Meters", "output": "json"})
        return float(payload["value"])
    except Exception:  # noqa: BLE001 - elevation is enrichment, not required
        return None


def fetch_streetview(
    lon: float, lat: float, api_key: str, out_dir: Path, size: str = "640x400"
) -> dict:
    """Check Street View coverage and save the nearest pano image."""

    metadata = http_json(
        STREETVIEW_METADATA_URL, {"location": f"{lat},{lon}", "key": api_key}
    )
    result = {"status": metadata.get("status", "UNKNOWN")}
    if result["status"] != "OK":
        return result
    result.update(
        {
            "pano_id": metadata.get("pano_id", ""),
            "date": metadata.get("date", ""),
            "pano_lat": metadata.get("location", {}).get("lat"),
            "pano_lon": metadata.get("location", {}).get("lng"),
        }
    )
    params = {"size": size, "location": f"{lat},{lon}", "fov": 90, "key": api_key}
    request = Request(f"{STREETVIEW_IMAGE_URL}?{urlencode(params)}", headers={"User-Agent": USER_AGENT})
    out_dir.mkdir(parents=True, exist_ok=True)
    image_path = out_dir / "streetview_pre_event.jpg"
    with urlopen(request, timeout=60) as response:
        image_path.write_bytes(response.read())
    result["image_path"] = image_path.as_posix()
    return result


def train_site_probe(
    embeddings_csv: str | Path,
    locations_csv: str | Path,
    out_json: str | Path = DEFAULT_PROBE_PATH,
) -> dict:
    """Fit the deployable AlphaEarth-only severity probe on the Milton dataset.

    Mirrors the `alphaearth_overhead` feature set with the repository's
    standard linear probe (balanced logistic regression); the grouped-CV
    reference for this feature family is macro-F1 0.5972 +/- 0.0733
    (docs/experiments_v2_results.md). Serialized as JSON coefficients.
    """

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.preprocessing import StandardScaler

    embeddings = pd.read_csv(embeddings_csv)
    locations = read_locations(locations_csv)
    labels = locations[["sample_id", "human_damage_perception"]]
    frame = embeddings.merge(labels, on="sample_id", how="inner")
    feature_cols = [col for col in embeddings.columns if col != "sample_id"]
    frame = frame.dropna(subset=feature_cols)
    frame = frame[frame["human_damage_perception"].isin(SEVERITY_CLASSES)]

    features = frame[feature_cols].to_numpy(dtype=float)
    target = frame["human_damage_perception"].to_numpy()
    scaler = StandardScaler().fit(features)
    model = LogisticRegression(class_weight="balanced", max_iter=2000)
    model.fit(scaler.transform(features), target)
    train_macro_f1 = float(
        f1_score(target, model.predict(scaler.transform(features)), average="macro")
    )

    payload = {
        "model": "logistic_balanced",
        "feature_set": "alphaearth_overhead",
        "feature_columns": feature_cols,
        "classes": list(model.classes_),
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": model.coef_.tolist(),
        "intercept": model.intercept_.tolist(),
        "n_train": int(len(frame)),
        "train_macro_f1_in_sample": train_macro_f1,
        "reference_grouped_cv_macro_f1": "0.5972 +/- 0.0733 (RF, experiments v2)",
        "training_event": "Hurricane Milton 2024, Horseshoe Beach FL",
        "trained_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def predict_severity(probe: dict, embedding: dict) -> dict:
    """Apply the JSON-serialized probe to one extracted embedding."""

    values = embedding["point"] + embedding["neighborhood"]
    if len(values) != len(probe["feature_columns"]):
        raise ValueError(
            f"Feature length mismatch: probe expects {len(probe['feature_columns'])}, "
            f"got {len(values)}"
        )
    scaled = [
        (value - mean) / scale
        for value, mean, scale in zip(values, probe["scaler_mean"], probe["scaler_scale"])
    ]
    logits = [
        sum(weight * feature for weight, feature in zip(row, scaled)) + intercept
        for row, intercept in zip(probe["coef"], probe["intercept"])
    ]
    peak = max(logits)
    exponentials = [math.exp(logit - peak) for logit in logits]
    total = sum(exponentials)
    probabilities = {
        cls: exp_value / total for cls, exp_value in zip(probe["classes"], exponentials)
    }
    predicted = max(probabilities, key=probabilities.get)
    return {"predicted_severity": predicted, "probabilities": probabilities}


def write_report(out_dir: Path, assessment: dict) -> Path:
    lines = [
        "# PrepStreet Site Assessment (research prototype)",
        "",
        f"- Address query: {assessment['address_query']}",
        f"- Matched: {assessment['geocode']['matched_address']} ({assessment['geocode']['geocoder']})",
        f"- Coordinates: {assessment['geocode']['lat']:.6f}, {assessment['geocode']['lon']:.6f}",
        f"- Generated (UTC): {assessment['generated_utc']}",
        "",
    ]
    prediction = assessment.get("prediction")
    if prediction:
        lines += ["## Predicted severity if a Milton-like hurricane struck this site", ""]
        for cls in SEVERITY_CLASSES:
            probability = prediction["probabilities"].get(cls, 0.0)
            bar = "#" * round(probability * 40)
            lines.append(f"- {cls:<9} {probability:6.1%}  {bar}")
        lines += ["", f"**Most likely class: {prediction['predicted_severity']}**", ""]
    else:
        lines += ["## Prediction unavailable", "", f"- Reason: {assessment.get('prediction_error', 'unknown')}", ""]

    lines += ["## Site context", ""]
    embedding = assessment.get("alphaearth", {})
    if embedding.get("year"):
        lines.append(
            f"- AlphaEarth embedding: year {embedding['year']}, point + {embedding['neighborhood_m']} m neighborhood mean (10 m scale)"
        )
    if assessment.get("elevation_m") is not None:
        lines.append(f"- USGS 3DEP elevation: {assessment['elevation_m']:.2f} m")
    streetview = assessment.get("streetview", {})
    if streetview.get("status") == "OK":
        lines.append(
            f"- Street View pano {streetview['pano_id']} ({streetview['date']}), saved to {streetview['image_path']}"
        )
    elif streetview:
        lines.append(f"- Street View: {streetview['status']}")
    else:
        lines.append("- Street View: not queried (no GOOGLE_MAPS_API_KEY)")

    lines += [
        "",
        "## Caveats (do not remove)",
        "",
        "1. The probe was trained on a single event and town (Hurricane Milton 2024,",
        "   Horseshoe Beach FL, n~2.5k). The protocol externally validates on Hurricane",
        "   Ian (87.5% oracle recovery), but predictions for arbitrary addresses are an",
        "   indicative vulnerability prior, not a calibrated absolute risk.",
        "2. No storm conditioning yet: the output answers 'relative severity if a",
        "   Milton-like storm struck', not 'what will storm X do' (phase 1).",
        "3. Reference skill: grouped-CV macro-F1 0.5972 for this feature set on the",
        "   training event; expect lower out of distribution. Wildfire transfer is",
        "   substantially weaker (Eaton: 70% recovery).",
        "",
    ]
    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def assess_address(
    address: str,
    out_dir: str | Path,
    probe_json: str | Path = DEFAULT_PROBE_PATH,
    year: int = 2023,
    ee_project: str | None = None,
    google_maps_api_key: str | None = None,
    allow_event_year: bool = False,
) -> dict:
    """Run the full phase-0 pipeline for one address and write the report."""

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    assessment: dict = {
        "address_query": address,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    assessment["geocode"] = geocode_address(address)
    lon, lat = assessment["geocode"]["lon"], assessment["geocode"]["lat"]

    try:
        assessment["alphaearth"] = extract_alphaearth_point(
            lon, lat, year=year, ee_project=ee_project, allow_event_year=allow_event_year
        )
        probe = json.loads(Path(probe_json).read_text(encoding="utf-8"))
        assessment["prediction"] = predict_severity(probe, assessment["alphaearth"])
        assessment["probe"] = {
            key: probe[key]
            for key in ("model", "feature_set", "training_event", "reference_grouped_cv_macro_f1")
        }
    except Exception as error:  # noqa: BLE001 - report the failure instead of dying
        assessment["prediction_error"] = str(error)

    assessment["elevation_m"] = fetch_elevation(lon, lat)
    if google_maps_api_key:
        try:
            assessment["streetview"] = fetch_streetview(lon, lat, google_maps_api_key, out_path)
        except Exception as error:  # noqa: BLE001
            assessment["streetview"] = {"status": f"ERROR: {error}"}

    (out_path / "assessment.json").write_text(
        json.dumps(
            {k: v for k, v in assessment.items() if k != "alphaearth"} | {
                "alphaearth": {
                    key: value
                    for key, value in assessment.get("alphaearth", {}).items()
                    if key in ("year", "neighborhood_m")
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    assessment["report_path"] = write_report(out_path, assessment).as_posix()
    return assessment
