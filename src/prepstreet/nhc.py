"""Download and export NHC GIS products for hurricane forecast features."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from html.parser import HTMLParser
import json
from pathlib import Path
import re
from typing import Iterable
from urllib.parse import urljoin
from urllib.request import urlopen, urlretrieve
import warnings
import zipfile


NHC_BASE_URL = "https://www.nhc.noaa.gov"
DEFAULT_STORM_ID = "AL142024"
DEFAULT_YEAR = 2024

PRODUCT_BEST_TRACK = "best-track"
PRODUCT_FORECAST_5DAY = "forecast-5day"
PRODUCT_FORECAST_RADII = "forecast-radii"
SUPPORTED_PRODUCTS = (PRODUCT_BEST_TRACK, PRODUCT_FORECAST_5DAY, PRODUCT_FORECAST_RADII)


@dataclass(frozen=True)
class DownloadedProduct:
    product: str
    advisory: str
    url: str
    zip_path: Path
    extract_dir: Path | None
    file_count: int


class _ZipLinkParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value and value.lower().endswith(".zip"):
                self.links.append(value)


def normalize_storm_id(storm_id: str) -> str:
    cleaned = storm_id.strip().lower()
    if not re.fullmatch(r"[a-z]{2}\d{6}", cleaned):
        raise ValueError("storm_id must look like AL142024.")
    return cleaned


def best_track_url(storm_id: str) -> str:
    storm = normalize_storm_id(storm_id)
    return f"{NHC_BASE_URL}/gis/best_track/{storm}_best_track.zip"


def forecast_archive_url(storm_id: str, year: int | str) -> str:
    storm = normalize_storm_id(storm_id)
    return f"{NHC_BASE_URL}/gis/archive_forecast_results.php?id={storm[:4]}&year={year}"


def best_track_archive_url(storm_id: str, year: int | str, storm_name: str = "MILTON") -> str:
    storm = normalize_storm_id(storm_id)
    return (
        f"{NHC_BASE_URL}/gis/archive_besttrack_results.php?"
        f"id={storm[:4]}&name=Hurricane+{storm_name.upper()}&year={year}"
    )


def advisory_archive_url(storm_name: str = "MILTON", year: int | str = DEFAULT_YEAR) -> str:
    return f"{NHC_BASE_URL}/archive/{year}/{storm_name.upper()}.shtml"


def discover_forecast_zip_urls(storm_id: str, year: int | str, products: Iterable[str]) -> list[tuple[str, str, str]]:
    """Return forecast GIS zip URLs as (product, advisory, url)."""

    storm = normalize_storm_id(storm_id)
    requested = set(products)
    with urlopen(forecast_archive_url(storm, year), timeout=30) as response:
        html = response.read().decode("utf-8", errors="ignore")

    parser = _ZipLinkParser()
    parser.feed(html)

    discovered: list[tuple[str, str, str]] = []
    for link in parser.links:
        filename = Path(link).name.lower()
        if not filename.startswith(storm):
            continue
        if "_5day_" in filename and PRODUCT_FORECAST_5DAY in requested:
            advisory = filename.replace(f"{storm}_5day_", "").replace(".zip", "")
            discovered.append((PRODUCT_FORECAST_5DAY, advisory.upper(), urljoin(f"{NHC_BASE_URL}/gis/", link)))
        elif "_fcst_" in filename and PRODUCT_FORECAST_RADII in requested:
            advisory = filename.replace(f"{storm}_fcst_", "").replace(".zip", "")
            discovered.append((PRODUCT_FORECAST_RADII, advisory.upper(), urljoin(f"{NHC_BASE_URL}/gis/", link)))

    return sorted(discovered, key=lambda item: (item[0], item[1]))


def fetch_nhc_products(
    storm_id: str = DEFAULT_STORM_ID,
    year: int | str = DEFAULT_YEAR,
    output_dir: str | Path = "data/external/nhc/AL142024",
    products: Iterable[str] = SUPPORTED_PRODUCTS,
    unzip: bool = True,
) -> list[DownloadedProduct]:
    """Download selected NHC GIS products and optionally unzip them."""

    storm = normalize_storm_id(storm_id)
    requested = tuple(products)
    unsupported = sorted(set(requested) - set(SUPPORTED_PRODUCTS))
    if unsupported:
        raise ValueError(f"Unsupported NHC products: {', '.join(unsupported)}")

    root = Path(output_dir)
    downloads_dir = root / "downloads"
    shapefiles_dir = root / "shapefiles"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    shapefiles_dir.mkdir(parents=True, exist_ok=True)

    plan: list[tuple[str, str, str]] = []
    if PRODUCT_BEST_TRACK in requested:
        plan.append((PRODUCT_BEST_TRACK, "best", best_track_url(storm)))
    plan.extend(discover_forecast_zip_urls(storm, year, requested))

    downloaded: list[DownloadedProduct] = []
    for product, advisory, url in plan:
        product_dir = downloads_dir / product
        product_dir.mkdir(parents=True, exist_ok=True)
        zip_path = product_dir / Path(url).name
        if not zip_path.exists():
            urlretrieve(url, zip_path)

        extract_dir = None
        file_count = 0
        if unzip:
            extract_dir = shapefiles_dir / product / zip_path.stem
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as archive:
                archive.extractall(extract_dir)
                file_count = len(archive.namelist())

        downloaded.append(
            DownloadedProduct(
                product=product,
                advisory=advisory,
                url=url,
                zip_path=zip_path,
                extract_dir=extract_dir,
                file_count=file_count,
            )
        )

    write_download_manifest(root, storm, year, downloaded)
    return downloaded


def export_nhc_shapefiles(
    input_dir: str | Path = "data/external/nhc/AL142024",
    output_dir: str | Path = "data/processed/nhc/AL142024",
) -> dict:
    """Export NHC shapefiles to CSV and GeoJSON layer files."""

    try:
        import shapefile
    except ImportError as exc:
        raise RuntimeError("pyshp is required. Install with `pip install -e .` or `pip install pyshp`.") from exc
    shapefile.VERBOSE = False

    source_root = Path(input_dir)
    shapefiles_root = source_root / "shapefiles"
    processed_root = Path(output_dir)
    processed_root.mkdir(parents=True, exist_ok=True)

    layer_rows = []
    for shp_path in sorted(shapefiles_root.rglob("*.shp")):
        rel = shp_path.relative_to(shapefiles_root)
        layer_name = "_".join(rel.with_suffix("").parts)
        reader = shapefile.Reader(str(shp_path))
        fields = [field[0] for field in reader.fields[1:]]
        records = reader.shapeRecords()

        csv_path = processed_root / "csv" / f"{layer_name}.csv"
        geojson_path = processed_root / "geojson" / f"{layer_name}.geojson"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        geojson_path.parent.mkdir(parents=True, exist_ok=True)

        csv_rows = []
        features = []
        for idx, shape_record in enumerate(records):
            attrs = dict(zip(fields, list(shape_record.record)))
            shape = shape_record.shape
            row = {
                "feature_id": idx,
                "geometry_type": shape.shapeTypeName,
                "num_points": len(shape.points),
                "bbox": json.dumps(getattr(shape, "bbox", [])),
            }
            if shape.shapeTypeName == "POINT" and shape.points:
                row["lon"] = shape.points[0][0]
                row["lat"] = shape.points[0][1]
            row.update(attrs)
            csv_rows.append(row)
            features.append(
                {
                    "type": "Feature",
                    "properties": attrs,
                    "geometry": _shape_geo_interface(shape),
                }
            )

        fieldnames = sorted({key for row in csv_rows for key in row.keys()})
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(csv_rows)

        geojson = {"type": "FeatureCollection", "features": features}
        geojson_path.write_text(json.dumps(geojson, ensure_ascii=False), encoding="utf-8")

        layer_rows.append(
            {
                "layer": layer_name,
                "source_shapefile": rel.as_posix(),
                "record_count": len(records),
                "shape_type": reader.shapeTypeName,
                "csv_path": csv_path.relative_to(processed_root).as_posix(),
                "geojson_path": geojson_path.relative_to(processed_root).as_posix(),
            }
        )

    manifest_path = processed_root / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["layer", "source_shapefile", "record_count", "shape_type", "csv_path", "geojson_path"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(layer_rows)

    profile = {
        "input_dir": str(source_root),
        "output_dir": str(processed_root),
        "layers": len(layer_rows),
        "records": int(sum(row["record_count"] for row in layer_rows)),
        "manifest": str(manifest_path),
        "shape_type_counts": _count_values(layer_rows, "shape_type"),
    }
    (processed_root / "profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    return profile


def prepare_nhc_products(
    storm_id: str = DEFAULT_STORM_ID,
    year: int | str = DEFAULT_YEAR,
    raw_dir: str | Path = "data/external/nhc/AL142024",
    processed_dir: str | Path = "data/processed/nhc/AL142024",
    products: Iterable[str] = SUPPORTED_PRODUCTS,
    metadata_out: str | Path | None = None,
) -> dict:
    downloaded = fetch_nhc_products(storm_id=storm_id, year=year, output_dir=raw_dir, products=products, unzip=True)
    export_profile = export_nhc_shapefiles(input_dir=raw_dir, output_dir=processed_dir)
    payload = {
        "storm_id": normalize_storm_id(storm_id).upper(),
        "year": int(year),
        "products": list(products),
        "download_count": len(downloaded),
        "raw_dir": str(Path(raw_dir)),
        "processed_dir": str(Path(processed_dir)),
        "layers": export_profile["layers"],
        "records": export_profile["records"],
        "official_sources": official_source_links(storm_id, year),
    }
    if metadata_out:
        path = Path(metadata_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def write_download_manifest(
    root: Path,
    storm_id: str,
    year: int | str,
    downloaded: list[DownloadedProduct],
) -> None:
    rows = [
        {
            "product": item.product,
            "advisory": item.advisory,
            "url": item.url,
            "zip_path": item.zip_path.relative_to(root).as_posix(),
            "extract_dir": item.extract_dir.relative_to(root).as_posix() if item.extract_dir else "",
            "file_count": item.file_count,
        }
        for item in downloaded
    ]
    manifest = {
        "storm_id": normalize_storm_id(storm_id).upper(),
        "year": int(year),
        "download_count": len(downloaded),
        "official_sources": official_source_links(storm_id, year),
        "files": rows,
    }
    (root / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def official_source_links(storm_id: str, year: int | str) -> dict[str, str]:
    return {
        "nhc_best_track_gis": best_track_archive_url(storm_id, year),
        "nhc_forecast_gis_archive": forecast_archive_url(storm_id, year),
        "nhc_advisory_archive": advisory_archive_url("MILTON", year),
    }


def _count_values(rows: list[dict], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, ""))
        counts[value] = counts.get(value, 0) + 1
    return counts


def _shape_geo_interface(shape) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return shape.__geo_interface__
