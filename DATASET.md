# PrepStreet Bi-temporal Hurricane Dataset

This dataset card documents the current local copy used to initialize the PrepStreet repository.

## Purpose

The dataset supports research on preparedness-oriented street-view damage scenario generation. It pairs pre-disaster and post-disaster street-view imagery with labels, semantic damage scores, location metadata, and text descriptions. The intended use is to learn from historical disaster outcomes while keeping future inference limited to information available before a disaster occurs.

## Case Study

| Field | Value |
| --- | --- |
| Study area | Horseshoe Beach, Florida |
| Disaster context | Hurricane Milton, 2024 |
| Image pairing | 2023 pre-disaster image and 2024 post-disaster image |
| Primary metadata file | `Location.csv` |
| Boundary data | `Horseshoe_Beach_City_Boundary.*` shapefile sidecar files |

## Local Layout

```text
Bi-temporal_hurricane/
  folder_0/
    <pre_id>_vs_<post_id>(<index>)/
      <pre_id>_2023.png
      <post_id>_2024.png
  folder_1/
    ...
  folder_2/
    ...
  Horseshoe_Beach_City_Boundary.*
  Location.csv
```

Committed non-image copy:

```text
data/reference/bi_temporal_hurricane/
  Location.csv
  boundary/
    Horseshoe_Beach_City_Boundary.*
data/reference/annotations/
  llm_human_damage_annotations.xlsx
```

## Inventory

| Split folder | Samples | PNG files | Folder-level label from `human_damage_perception` |
| --- | ---: | ---: | --- |
| `folder_0` | 657 | 1,314 | `mild` |
| `folder_1` | 1,196 | 2,392 | `Moderate` |
| `folder_2` | 703 | 1,406 | `Severe` |
| Total | 2,556 | 5,112 | - |

The first 200 inspected images were `1024x512` PNG files.

## Metadata Columns

| Column | Description |
| --- | --- |
| `score` | Overall numeric damage score. |
| `trees` | Numeric semantic score for tree or vegetation damage. |
| `trash` | Numeric semantic score for debris, trash, or cleanup burden. |
| `building` | Numeric semantic score for building or structural damage. |
| `water` | Numeric semantic score for water, flooding, or drainage impact. |
| `image_path` | Source image identifier from the upstream processing pipeline. |
| `year` | Metadata year, currently `2024` for all rows. |
| `root` | Upstream sample directory path. The basename matches the local pair directory. |
| `summary` | List-like text field with damage descriptions. |
| `contrast` | Text description comparing pre- and post-disaster scenes. |
| `lon` | Longitude. |
| `lat` | Latitude. |
| `human_damage_perception` | Human-perceived folder-level damage class. |

## Canonical Severity Label

Use `human_damage_perception` as the canonical severity target for all classification, aggregation, and evaluation experiments.

The incorrect upstream severity field has been removed from the committed metadata and derived modeling tables. Generated modeling tables use `target_human_damage_perception` to make the target explicit.

## LLM and Human Annotation Workbook

Additional sample-level annotation text is committed at:

```text
data/reference/annotations/llm_human_damage_annotations.xlsx
```

The workbook has one sheet with 2,556 rows and these columns:

| Column | Description |
| --- | --- |
| `root` | Sample directory id matching the image-pair directory. |
| `summary_contrast-llm` | LLM-generated damage summaries and pre/post contrast text. |
| `human_damage_perception` | Human damage severity label. |
| `txt_content-human` | Human-written object and damage description text. |

## Label Notes

Current canonical severity distribution from `Location.csv`:

| Label field | Distribution |
| --- | --- |
| `human_damage_perception` | `mild`: 657, `Moderate`: 1,196, `Severe`: 703 |

## Geographic Range

| Field | Min | Max |
| --- | ---: | ---: |
| Longitude | -83.29552889 | -83.28146338 |
| Latitude | 29.43700005 | 29.44565662 |

## Recommended Derived Files

Generate these locally instead of editing them by hand:

```powershell
prepstreet profile --data-root "<Bi-temporal_hurricane>" --out metadata/dataset_profile.json
prepstreet build-manifest --data-root "<Bi-temporal_hurricane>" --out metadata/manifest.csv
prepstreet validate --data-root "<Bi-temporal_hurricane>" --out metadata/validation_report.json
```

`metadata/manifest.csv` is intentionally ignored by git because it can contain local absolute paths and long text fields. Regenerate it whenever the dataset moves or changes.

## Hurricane Forecast / Track Context

The street-view image dataset is paired with official NHC GIS products for Hurricane Milton (`AL142024`) as the hazard context layer.

Local generated paths:

```text
data/external/nhc/AL142024/   # downloaded raw NHC zip files and extracted shapefiles
data/processed/nhc/AL142024/  # CSV and GeoJSON exports
metadata/nhc_al142024_profile.json
```

Committed non-image copy:

```text
data/reference/nhc/AL142024/
  downloads/
  shapefiles/
  processed/
  download_manifest.json
  extended/
    downloads/
    shapefiles/
    processed/
    extended_manifest.json
```

Current processed inventory:

| Item | Count |
| --- | ---: |
| NHC zip downloads | 83 |
| Exported GIS layers | 247 |
| Exported layer records | 1,906 |

Included NHC products:

| Product | Contents |
| --- | --- |
| `best-track` | Best-track points, line, wind radii, and wind swath |
| `forecast-5day` | Advisory-level 5-day forecast points, forecast line, and uncertainty cone polygon |
| `forecast-radii` | Advisory-level initial and forecast wind-radii polygons |

Expanded NHC products now included:

| Product | Current repository copy |
| --- | --- |
| Wind speed probabilities | 24 WSP 5 km shapefile zip cycles from `2024100500` through `2024101018`, exported to 72 CSV/GeoJSON layers for 34/50/64 kt probabilities |
| Tropical-storm-force wind arrival time | 46 NHC TOA/TOD GRIB2 files for AL142024 34 kt and 50 kt advisories |
| Storm surge inundation | NHC `AL142024_inundation_latest.zip` GeoTIFF package plus source manifest |
| Peak surge ranges | 274 parsed rows from NHC public advisories, with coastal segment and low/high feet |

Useful exported layers include:

| Layer pattern | Use |
| --- | --- |
| `best-track_*_pts.csv` | Observed storm center positions and intensity |
| `forecast-5day_*_pts.csv` | Forecast storm positions by advisory and lead time |
| `forecast-5day_*_pgn.geojson` | Forecast cone polygons |
| `forecast-radii_*_forecastradii.csv` | Wind-radii attributes such as `RADII`, `TAU`, `NE`, `NW`, `SE`, and `SW` |

Official sources are listed in `metadata/nhc_al142024_profile.json`.

Expanded product sources and counts are listed in `metadata/nhc_al142024_extended_profile.json`.

## Spatial Context and Derived Tables

The repository includes auxiliary non-image spatial context for the Horseshoe Beach study area:

```text
data/reference/spatial_context/
  environmental_context_profile.json
  nsi_horseshoe_beach_structures.geojson
  osm_horseshoe_beach_buildings.geojson
  osm_horseshoe_beach_roads.geojson
  osm_horseshoe_beach_water.geojson
  sample_environmental_features.csv
  overpass_horseshoe_beach.json
  sample_spatial_features.csv
  socioeconomic_context.csv
  spatial_splits.csv
  street_segment_risk.csv
  spatial_context_profile.json
```

Current spatial-context inventory:

| Item | Count |
| --- | ---: |
| OSM building features | 12 |
| NSI structure inventory points | 553 |
| OSM road / street segment features | 71 |
| OSM water / wetland / waterway features | 74 |
| Sample-level spatial feature rows | 2,556 |
| Sample-level environmental feature rows | 2,556 |
| Street-segment risk rows | 45 |
| Spatial split rows | 2,556 |

Current spatial split distribution:

| Split | Rows |
| --- | ---: |
| `train` | 1,789 |
| `val` | 383 |
| `test` | 384 |

The split is generated at the nearest-street-segment group level to reduce spatial leakage. `street_segment_risk.csv` aggregates observed labels and semantic scores by nearest OSM street segment for risk-map and inspection-priority experiments.

The tract-level socioeconomic context currently maps the study area to Census Tract `12029970202` in Dixie County, Florida and includes population, median household income, poverty, housing tenure, and no-vehicle household fields from the Census Reporter ACS endpoint.

`sample_environmental_features.csv` adds NSI nearest-structure and 50 m structure summary fields, USGS 3DEP elevation, and 2023 NLCD tree-canopy, impervious-surface, and land-cover values for each sample point.

## Responsible Use

The repository does not declare redistribution rights for the raw imagery. Keep raw images, shapefiles, and generated visual contact sheets local unless data licensing and privacy review permit sharing. Prefer publishing code, metadata schemas, aggregate statistics, and trained-model documentation separately from raw images.

The tracked tables come from third-party sources, each under its own terms:

| Source | Used for | Terms |
| --- | --- | --- |
| Yang et al. (2025), *Computers, Environment and Urban Systems* | Milton bi-temporal pairs, labels, annotations | Cite the paper; check with the authors before redistributing imagery |
| CVIAN (Li et al., 2025, *ISPRS J. Photogramm.*) | Ian samples | Follow the CVIAN dataset license |
| Mapillary | Pre-event street-view matches (image ids only) | Mapillary terms of use (CC BY-SA for imagery) |
| NOAA NHC, FEMA NFHL, U.S. Census, USACE NSI, OpenStreetMap | Hazard and context features | Public-domain U.S. government data; OSM under ODbL |
| Google Earth Engine AlphaEarth embeddings | Pre-event embeddings | Earth Engine terms of service |

Sample coordinates point to individual streets and properties, and the labels describe damage to them. Use the coordinates and labels for research at the street-segment or block level. Do not use them to identify, contact, or assess individual residents or properties.

