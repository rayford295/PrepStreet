# Tracked Reference Data

This directory contains non-image data that is safe to keep in the repository.

## Contents

```text
data/reference/
  annotations/
    llm_human_damage_annotations.xlsx
    README.md
  bi_temporal_hurricane/
    Location.csv
    boundary/
      Horseshoe_Beach_City_Boundary.*
  nhc/
    AL142024/
      downloads/
      shapefiles/
      processed/
      download_manifest.json
      extended/
        downloads/
        shapefiles/
        processed/
        extended_manifest.json
  spatial_context/
    nsi_horseshoe_beach_structures.geojson
    sample_environmental_features.csv
    osm_horseshoe_beach_buildings.geojson
    osm_horseshoe_beach_roads.geojson
    osm_horseshoe_beach_water.geojson
    sample_spatial_features.csv
    socioeconomic_context.csv
    spatial_splits.csv
    street_segment_risk.csv
  label_audit/
    annotation_workbook_join_audit.csv
    human_damage_label_distribution.csv
    label_audit_profile.json
  modeling_features/
    sample_hazard_features.csv
  external_validation/
    ian_hurricane_original/
    eaton_component_direction_v1/
    ian_alphaearth_2021.csv
    eaton_alphaearth_2024.csv
    ian_full_stack/
      ian_locations.csv
      hazard_features/
      environmental_features/
      nonstreet_stack/
    ian_alphaearth_2021/
    eaton_alphaearth_2024/
    alphaearth_post_street_comparison/
```

Raw street-view PNG files are intentionally not included. They remain in the local dataset root:

```text
disaster-dataset-Yifan-all/Bi-temporal_hurricane
```

## Annotation Data

`annotations/llm_human_damage_annotations.xlsx` contains 2,556 sample-level annotation rows. It preserves the LLM-generated summary/contrast text, the human damage perception label, and the human-written object/damage description text.

Use `human_damage_perception` as the canonical severity target. The incorrect upstream severity field has been removed from the committed metadata and derived tables.

## Rebuilding NHC Data

The NHC data here can be regenerated with:

```powershell
prepstreet nhc-prepare `
  --storm-id AL142024 `
  --year 2024 `
  --raw-dir data/external/nhc/AL142024 `
  --processed-dir data/processed/nhc/AL142024 `
  --metadata-out metadata/nhc_al142024_profile.json
```

After regeneration, copy the non-image outputs into `data/reference/nhc/AL142024/` if you want the repository copy refreshed.

## Rebuilding Expanded Context

Expanded NHC hazard layers:

```powershell
prepstreet nhc-extended-prepare `
  --storm-id AL142024 `
  --year 2024 `
  --out data/reference/nhc/AL142024/extended `
  --metadata-out metadata/nhc_al142024_extended_profile.json
```

Current expanded NHC inventory:

| Item | Count |
| --- | ---: |
| WSP 5 km zip cycles | 24 |
| WSP exported CSV/GeoJSON layers | 72 |
| TOA/TOD GRIB2 files | 46 |
| Storm-surge inundation zip files | 1 |
| Parsed peak-surge rows | 274 |

Spatial context and derived modeling tables:

```powershell
prepstreet build-spatial-context `
  --locations-csv data/reference/bi_temporal_hurricane/Location.csv `
  --out data/reference/spatial_context `
  --metadata-out metadata/spatial_context_profile.json

prepstreet build-environmental-context `
  --locations-csv data/reference/bi_temporal_hurricane/Location.csv `
  --out data/reference/spatial_context `
  --metadata-out metadata/environmental_context_profile.json

prepstreet audit-labels `
  --locations-csv data/reference/bi_temporal_hurricane/Location.csv `
  --annotations-xlsx data/reference/annotations/llm_human_damage_annotations.xlsx `
  --out data/reference/label_audit `
  --metadata-out metadata/label_audit_profile.json

prepstreet build-hazard-features `
  --locations-csv data/reference/bi_temporal_hurricane/Location.csv `
  --out data/reference/modeling_features `
  --metadata-out metadata/sample_hazard_features_profile.json
```

Current spatial inventory:

| Item | Count |
| --- | ---: |
| OSM buildings | 12 |
| NSI structures | 553 |
| OSM road segments | 71 |
| OSM water features | 74 |
| Environmental feature rows | 2,556 |
| Spatial split rows | 2,556 |
| Street-segment risk rows | 45 |

## AlphaEarth External Validation

`external_validation/` contains the portable pieces needed to reproduce the
Ian hurricane and Eaton wildfire AlphaEarth validation without re-querying
Earth Engine, plus the first Ian non-street stack extension:

- frozen split/protocol CSVs;
- sampled 2021 Ian and 2024 Eaton AlphaEarth feature tables;
- location tables used for Earth Engine sampling;
- Ian hazard/environmental derived feature tables;
- metrics, predictions, run profiles, and comparison tables.

The corresponding scripts are:

```powershell
python scripts\ian_alphaearth_validation.py
python scripts\ian_nonstreet_stack_validation.py
python scripts\eaton_alphaearth_validation.py
```

See `docs/alphaearth_api_usage.md` and
`docs/results/alphaearth_external_validation.md` for project setup,
leakage rules, and interpretation.

## Sources

- NHC GIS products and archives: `https://www.nhc.noaa.gov/gis/`
- NHC WSP archive: `https://www.nhc.noaa.gov/gis/archive_wsp.php?year=2024`
- NHC TOA GRIB2 directory: `https://ftp.nhc.ncep.noaa.gov/toa/2024/`
- NHC storm-surge inundation forecasts: `https://www.nhc.noaa.gov/gis/inundation/forecasts/`
- NHC Milton advisories and graphics: `https://www.nhc.noaa.gov/archive/2024/MILTON.shtml`
- USACE National Structure Inventory API: `https://nsi.sec.usace.army.mil/nsiapi/`
- USGS Elevation Point Query Service: `https://epqs.nationalmap.gov/v1/docs`
- MRLC/NLCD data services: `https://www.mrlc.gov/data-services-page`
- OpenStreetMap/Overpass API: `https://overpass-api.de/api/interpreter`
- Census geocoder: `https://geocoding.geo.census.gov/geocoder/`
- Census Reporter ACS endpoint: `https://api.censusreporter.org/`
