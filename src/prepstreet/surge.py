"""Point-sample NHC potential storm-surge inundation rasters at street-view locations.

NHC publishes per-advisory Potential Storm Surge Flooding (inundation) GeoTIFFs.
For Milton (AL142024) the final advisory's raster window shifted south-east and
excludes Horseshoe Beach, but the pre-landfall advisories (05-15) - the products
actually available during preparedness operations - cover the study area."""

from __future__ import annotations

import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd


INUNDATION_URL = "https://www.nhc.noaa.gov/gis/inundation/forecasts/AL1424_{advisory}_inundation.zip"
DEFAULT_ADVISORIES = ("05", "08", "10", "12", "15")


def build_surge_features(
    locations_csv: str | Path = "data/reference/bi_temporal_hurricane/Location.csv",
    raw_dir: str | Path = "data/external/nhc/AL142024/inundation",
    output_csv: str | Path = "data/reference/modeling_features/sample_surge_features.csv",
    metadata_out: str | Path = "metadata/sample_surge_features_profile.json",
    advisories: tuple[str, ...] = DEFAULT_ADVISORIES,
) -> dict:
    import rasterio
    import urllib.request

    locations = pd.read_csv(locations_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    locations["sample_id"] = locations["root"].map(lambda value: Path(str(value)).name)
    lons = locations["lon"].astype(float).to_numpy()
    lats = locations["lat"].astype(float).to_numpy()

    raw = Path(raw_dir)
    raw.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame({"sample_id": locations["sample_id"], "lon": lons, "lat": lats})
    advisory_meta = {}
    for advisory in advisories:
        zip_path = raw / f"AL1424_{advisory}_inundation.zip"
        if not zip_path.exists():
            urllib.request.urlretrieve(INUNDATION_URL.format(advisory=advisory), zip_path)
        extract_dir = raw / f"adv_{advisory}"
        if not extract_dir.exists():
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(extract_dir)
        tifs = sorted(extract_dir.glob("*.tif"))
        if not tifs:
            advisory_meta[advisory] = {"status": "no_tif_found"}
            continue

        with rasterio.open(tifs[0]) as src:
            bounds = src.bounds
            covered = (
                (lons >= bounds.left) & (lons <= bounds.right)
                & (lats >= bounds.bottom) & (lats <= bounds.top)
            )
            values = np.full(len(lons), np.nan)
            coords = [(lon, lat) for lon, lat in zip(lons[covered], lats[covered])]
            if coords:
                sampled = np.array([v[0] for v in src.sample(coords)], dtype=np.float64)
                if src.nodata is not None:
                    sampled = np.where(sampled == src.nodata, 0.0, sampled)
                values[covered] = sampled

        column = f"surge_adv{advisory}_category"
        frame[column] = values
        frame[f"surge_adv{advisory}_status"] = np.where(covered, "ok", "outside_raster_extent")
        advisory_meta[advisory] = {
            "raster": tifs[0].name,
            "covered_points": int(covered.sum()),
            "nonzero_points": int(np.nansum(values > 0)),
            "value_min": float(np.nanmin(values)),
            "value_max": float(np.nanmax(values)),
            "value_mean": round(float(np.nanmean(values)), 4),
        }
        print(
            f"adv{advisory}: covered {int(covered.sum())}/{len(lons)}, "
            f"category range {np.nanmin(values):.0f}-{np.nanmax(values):.0f}",
            flush=True,
        )

    category_columns = [c for c in frame.columns if c.endswith("_category")]
    frame["surge_max_category"] = frame[category_columns].max(axis=1)
    frame["surge_mean_category"] = frame[category_columns].mean(axis=1).round(4)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)

    payload = {
        "locations_csv": str(locations_csv),
        "sample_count": int(len(frame)),
        "advisories": advisory_meta,
        "notes": [
            "Pixel values are NHC Potential Storm Surge Flooding categories (VAT 1-5; roughly "
            "1: up to 1 ft ... 5: greater than 9 ft above ground; 0 = dry/nodata).",
            "The final advisory (22) raster window excludes Horseshoe Beach; pre-landfall advisories 05-15 cover it "
            "and are the forecast-time products relevant to preparedness.",
        ],
        "files": {"sample_surge_features": out_path.as_posix()},
    }
    metadata_path = Path(metadata_out)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
