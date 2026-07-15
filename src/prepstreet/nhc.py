"""Download and export NHC GIS products for hurricane forecast features."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import html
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

PRODUCT_WSP = "wind-speed-probabilities"
PRODUCT_ARRIVAL_TIME = "arrival-time"
PRODUCT_STORM_SURGE_INUNDATION = "storm-surge-inundation"
PRODUCT_PEAK_SURGE = "peak-surge"

DEFAULT_WSP_CYCLE_START = "2024100500"
DEFAULT_WSP_CYCLE_END = "2024101018"
INUNDATION_MODE_LATEST = "latest"
INUNDATION_MODE_ALL = "all"
SUPPORTED_INUNDATION_MODES = (INUNDATION_MODE_LATEST, INUNDATION_MODE_ALL)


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


class _HrefParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value:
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


def wsp_archive_url(year: int | str) -> str:
    return f"{NHC_BASE_URL}/gis/archive_wsp.php?year={year}"


def toa_directory_url(year: int | str) -> str:
    return f"https://ftp.nhc.ncep.noaa.gov/toa/{year}/"


def inundation_forecast_directory_url() -> str:
    return f"{NHC_BASE_URL}/gis/inundation/forecasts/"


def graphics_archive_url(storm_name: str = "MILTON", year: int | str = DEFAULT_YEAR) -> str:
    return f"{NHC_BASE_URL}/archive/{year}/{storm_name.upper()}_graphics.php"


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


def discover_wsp_archive_zip_urls(
    year: int | str = DEFAULT_YEAR,
    cycle_start: str = DEFAULT_WSP_CYCLE_START,
    cycle_end: str = DEFAULT_WSP_CYCLE_END,
) -> list[tuple[str, str, str]]:
    """Return WSP 5 km shapefile zip URLs as (product, cycle, url)."""

    with urlopen(wsp_archive_url(year), timeout=30) as response:
        html_text = response.read().decode("utf-8", errors="ignore")

    parser = _HrefParser()
    parser.feed(html_text)
    discovered: list[tuple[str, str, str]] = []
    for link in parser.links:
        filename = Path(link).name
        match = re.fullmatch(r"(\d{10})_wsp_120hr5km\.zip", filename)
        if not match:
            continue
        cycle = match.group(1)
        if cycle_start <= cycle <= cycle_end:
            discovered.append((PRODUCT_WSP, cycle, urljoin(f"{NHC_BASE_URL}/gis/", link)))

    return sorted(discovered, key=lambda item: item[1])


def discover_arrival_time_grib_urls(
    storm_id: str = DEFAULT_STORM_ID,
    year: int | str = DEFAULT_YEAR,
) -> list[tuple[str, str, str]]:
    """Return NHC time-of-arrival GRIB2 URLs as (product, advisory, url)."""

    storm = normalize_storm_id(storm_id).upper()
    directory = toa_directory_url(year)
    with urlopen(directory, timeout=30) as response:
        html_text = response.read().decode("utf-8", errors="ignore")

    parser = _HrefParser()
    parser.feed(html_text)
    discovered: list[tuple[str, str, str]] = []
    pattern = re.compile(rf"{storm}_TOA_TOD_(34|50)kt_adv(\d{{3}})\.grib2", re.IGNORECASE)
    for link in parser.links:
        filename = Path(link).name
        match = pattern.fullmatch(filename)
        if match:
            advisory = f"adv{match.group(2)}_{match.group(1)}kt"
            discovered.append((PRODUCT_ARRIVAL_TIME, advisory, urljoin(directory, link)))

    return sorted(discovered, key=lambda item: item[1])


def storm_short_id(storm_id: str) -> str:
    storm = normalize_storm_id(storm_id).upper()
    return f"{storm[:4]}{storm[-2:]}"


def discover_inundation_zip_urls(
    storm_id: str = DEFAULT_STORM_ID,
    mode: str = INUNDATION_MODE_LATEST,
) -> list[tuple[str, str, str]]:
    """Return storm-surge inundation zip URLs as (product, advisory, url)."""

    if mode not in SUPPORTED_INUNDATION_MODES:
        raise ValueError(f"Unsupported inundation mode: {mode}")

    directory = inundation_forecast_directory_url()
    short_id = storm_short_id(storm_id)
    storm = normalize_storm_id(storm_id).upper()

    with urlopen(directory, timeout=30) as response:
        html_text = response.read().decode("utf-8", errors="ignore")

    parser = _HrefParser()
    parser.feed(html_text)
    discovered: list[tuple[str, str, str]] = []
    if mode == INUNDATION_MODE_LATEST:
        filename = f"{storm}_inundation_latest.zip"
        for link in parser.links:
            if Path(link).name == filename:
                discovered.append((PRODUCT_STORM_SURGE_INUNDATION, "latest", urljoin(directory, link)))
                break
        return discovered

    pattern = re.compile(rf"{short_id}_(\d{{2}})_inundation\.zip", re.IGNORECASE)
    for link in parser.links:
        filename = Path(link).name
        match = pattern.fullmatch(filename)
        if match:
            discovered.append((PRODUCT_STORM_SURGE_INUNDATION, f"adv{match.group(1)}", urljoin(directory, link)))

    return sorted(discovered, key=lambda item: item[1])


def fetch_nhc_products(
    storm_id: str = DEFAULT_STORM_ID,
    year: int | str = DEFAULT_YEAR,
    output_dir: str | Path = "data/external/nhc/AL142024",
    products: Iterable[str] = SUPPORTED_PRODUCTS,
    unzip: bool = True,
    storm_name: str = "MILTON",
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

    write_download_manifest(root, storm, year, downloaded, storm_name=storm_name)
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
    storm_name: str = "MILTON",
    metadata_out: str | Path | None = None,
) -> dict:
    downloaded = fetch_nhc_products(
        storm_id=storm_id,
        year=year,
        output_dir=raw_dir,
        products=products,
        unzip=True,
        storm_name=storm_name,
    )
    export_profile = export_nhc_shapefiles(input_dir=raw_dir, output_dir=processed_dir)
    payload = {
        "storm_id": normalize_storm_id(storm_id).upper(),
        "storm_name": storm_name.upper(),
        "year": int(year),
        "products": list(products),
        "download_count": len(downloaded),
        "raw_dir": str(Path(raw_dir)),
        "processed_dir": str(Path(processed_dir)),
        "layers": export_profile["layers"],
        "records": export_profile["records"],
        "official_sources": official_source_links(storm_id, year, storm_name=storm_name),
    }
    if metadata_out:
        path = Path(metadata_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def fetch_extended_nhc_products(
    storm_id: str = DEFAULT_STORM_ID,
    year: int | str = DEFAULT_YEAR,
    output_dir: str | Path = "data/reference/nhc/AL142024/extended",
    processed_dir: str | Path | None = None,
    cycle_start: str = DEFAULT_WSP_CYCLE_START,
    cycle_end: str = DEFAULT_WSP_CYCLE_END,
    inundation_mode: str = INUNDATION_MODE_LATEST,
    storm_name: str = "MILTON",
    metadata_out: str | Path | None = None,
) -> dict:
    """Download extended NHC hazard products and export useful tabular layers."""

    storm = normalize_storm_id(storm_id).upper()
    root = Path(output_dir)
    downloads_dir = root / "downloads"
    shapefiles_dir = root / "shapefiles"
    downloads_dir.mkdir(parents=True, exist_ok=True)
    shapefiles_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[DownloadedProduct] = []
    plan = []
    plan.extend(discover_wsp_archive_zip_urls(year, cycle_start, cycle_end))
    plan.extend(discover_arrival_time_grib_urls(storm, year))
    plan.extend(discover_inundation_zip_urls(storm, mode=inundation_mode))

    for product, advisory, url in plan:
        product_dir = downloads_dir / product
        product_dir.mkdir(parents=True, exist_ok=True)
        target_path = product_dir / Path(url).name
        if not target_path.exists():
            urlretrieve(url, target_path)

        extract_dir = None
        file_count = 0
        if target_path.suffix.lower() == ".zip" and product == PRODUCT_WSP:
            extract_dir = shapefiles_dir / product / target_path.stem
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(target_path) as archive:
                archive.extractall(extract_dir)
                file_count = len(archive.namelist())

        downloaded.append(
            DownloadedProduct(
                product=product,
                advisory=advisory,
                url=url,
                zip_path=target_path,
                extract_dir=extract_dir,
                file_count=file_count,
            )
        )

    processed_root = Path(processed_dir) if processed_dir else root / "processed"
    export_profile = export_nhc_shapefiles(input_dir=root, output_dir=processed_root)
    peak_surge_rows = export_peak_surge_ranges(
        storm,
        year,
        root / "downloads" / PRODUCT_PEAK_SURGE,
        processed_root,
        storm_name=storm_name,
    )

    payload = {
        "storm_id": storm,
        "year": int(year),
        "wsp_cycle_start": cycle_start,
        "wsp_cycle_end": cycle_end,
        "inundation_mode": inundation_mode,
        "storm_name": storm_name.upper(),
        "download_count": len(downloaded),
        "download_counts_by_product": _count_values([item.__dict__ for item in downloaded], "product"),
        "wsp_layers": export_profile["layers"],
        "wsp_records": export_profile["records"],
        "peak_surge_rows": len(peak_surge_rows),
        "output_dir": str(root),
        "processed_dir": str(processed_root),
        "official_sources": extended_official_source_links(storm, year, storm_name=storm_name),
    }
    write_download_manifest(root, storm, year, downloaded, storm_name=storm_name)
    (root / "extended_manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if metadata_out:
        path = Path(metadata_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def discover_public_advisory_urls(storm_id: str = DEFAULT_STORM_ID, year: int | str = DEFAULT_YEAR) -> list[str]:
    return discover_public_advisory_urls_for_storm(storm_id=storm_id, year=year, storm_name="MILTON")


def discover_public_advisory_urls_for_storm(
    storm_id: str = DEFAULT_STORM_ID,
    year: int | str = DEFAULT_YEAR,
    storm_name: str = "MILTON",
) -> list[str]:
    storm = normalize_storm_id(storm_id)
    archive_url = advisory_archive_url(storm_name, year)
    with urlopen(archive_url, timeout=30) as response:
        html_text = response.read().decode("utf-8", errors="ignore")

    parser = _HrefParser()
    parser.feed(html_text)
    urls = []
    pattern = re.compile(rf"{storm}\.public(?:_a)?\.\d{{3}}\.shtml", re.IGNORECASE)
    for link in parser.links:
        if pattern.search(link):
            urls.append(urljoin(archive_url, link))
    return sorted(set(urls))


def export_peak_surge_ranges(
    storm_id: str = DEFAULT_STORM_ID,
    year: int | str = DEFAULT_YEAR,
    raw_dir: str | Path = "data/reference/nhc/AL142024/extended/downloads/peak-surge",
    output_dir: str | Path = "data/reference/nhc/AL142024/extended/processed",
    storm_name: str = "MILTON",
) -> list[dict]:
    """Parse storm-surge forecast ranges from NHC public advisories."""

    raw_root = Path(raw_dir)
    raw_root.mkdir(parents=True, exist_ok=True)
    processed_root = Path(output_dir)
    processed_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for url in discover_public_advisory_urls_for_storm(storm_id, year, storm_name=storm_name):
        filename = Path(url).stem + ".txt"
        raw_path = raw_root / filename
        if raw_path.exists():
            text = raw_path.read_text(encoding="utf-8")
        else:
            with urlopen(url, timeout=30) as response:
                html_text = response.read().decode("utf-8", errors="ignore")
            text = _extract_pre_text(html_text)
            raw_path.write_text(text, encoding="utf-8")

        metadata = _public_advisory_metadata(text, url)
        section = _extract_storm_surge_section(text)
        if not section:
            continue
        for segment, low_ft, high_ft in _parse_surge_ranges(section):
            row = dict(metadata)
            row.update(
                {
                    "coastal_segment": segment,
                    "surge_low_ft": low_ft,
                    "surge_high_ft": high_ft,
                }
            )
            rows.append(row)

    out_path = processed_root / "peak_surge_forecast_ranges.csv"
    fieldnames = ["advisory", "issue_time", "url", "coastal_segment", "surge_low_ft", "surge_high_ft"]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_download_manifest(
    root: Path,
    storm_id: str,
    year: int | str,
    downloaded: list[DownloadedProduct],
    storm_name: str = "MILTON",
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
        "storm_name": storm_name.upper(),
        "year": int(year),
        "download_count": len(downloaded),
        "official_sources": official_source_links(storm_id, year, storm_name=storm_name),
        "files": rows,
    }
    (root / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def official_source_links(
    storm_id: str,
    year: int | str,
    storm_name: str = "MILTON",
) -> dict[str, str]:
    return {
        "nhc_best_track_gis": best_track_archive_url(storm_id, year, storm_name=storm_name),
        "nhc_forecast_gis_archive": forecast_archive_url(storm_id, year),
        "nhc_advisory_archive": advisory_archive_url(storm_name, year),
    }


def extended_official_source_links(
    storm_id: str,
    year: int | str,
    storm_name: str = "MILTON",
) -> dict[str, str]:
    storm = normalize_storm_id(storm_id).upper()
    return {
        "nhc_gis_products": f"{NHC_BASE_URL}/gis/",
        "nhc_wsp_archive": wsp_archive_url(year),
        "nhc_toa_grib_directory": toa_directory_url(year),
        "nhc_inundation_forecasts": inundation_forecast_directory_url(),
        "nhc_graphics_archive": graphics_archive_url(storm_name, year),
        "nhc_public_advisory_archive": advisory_archive_url(storm_name, year),
        "nhc_storm_id": storm,
    }


def _extract_pre_text(html_text: str) -> str:
    match = re.search(r"<pre[^>]*>(.*?)</pre>", html_text, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        return html.unescape(re.sub(r"<[^>]+>", "", html_text))
    return html.unescape(match.group(1)).replace("\r\n", "\n")


def _public_advisory_metadata(text: str, url: str) -> dict[str, str]:
    advisory = ""
    issue_time = ""
    advisory_match = re.search(r"Advisory Number\s+([0-9A-Za-z ]+)", text)
    if advisory_match:
        advisory = " ".join(advisory_match.group(1).split())

    for line in text.splitlines():
        stripped = " ".join(line.split())
        if re.search(r"\b(AM|PM)\s+[A-Z]{3}\s+\w{3}\s+\w{3}\s+\d{2}\s+\d{4}\b", stripped):
            issue_time = stripped
            break

    return {"advisory": advisory, "issue_time": issue_time, "url": url}


def _extract_storm_surge_section(text: str) -> str:
    match = re.search(
        r"STORM SURGE:(.*?)(?:\n[A-Z][A-Z /-]{2,}:\s|\n\nNEXT ADVISORY)",
        text,
        flags=re.DOTALL,
    )
    return match.group(1).strip() if match else ""


def _parse_surge_ranges(section: str) -> list[tuple[str, int, int]]:
    rows: list[tuple[str, int, int]] = []
    for line in section.splitlines():
        stripped = " ".join(line.split())
        match = re.match(r"(.+?)\.\.\.(\d+)(?:-(\d+))?\s*ft\b", stripped, flags=re.IGNORECASE)
        if not match:
            continue
        low = int(match.group(2))
        high = int(match.group(3) or match.group(2))
        rows.append((match.group(1), low, high))
    return rows


def _count_values(rows: list[dict], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key, ""))
        counts[value] = counts.get(value, 0) + 1
    return counts


def _shape_geo_interface(shape) -> dict | None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return shape.__geo_interface__
        except Exception:
            return None
