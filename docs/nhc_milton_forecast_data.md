# NHC Milton Forecast Data

This note documents the non-image hurricane context data for PrepStreet.

## Scope

The image dataset remains `Bi-temporal_hurricane`. The additional hurricane data managed here are official NHC GIS products for Hurricane Milton (`AL142024`) in 2024:

- best track
- advisory-level 5-day forecast track and cone
- advisory-level initial and forecast wind radii

## Build Locally

```powershell
prepstreet nhc-prepare `
  --storm-id AL142024 `
  --year 2024 `
  --raw-dir data/external/nhc/AL142024 `
  --processed-dir data/processed/nhc/AL142024 `
  --metadata-out metadata/nhc_al142024_profile.json
```

The command downloads 83 official NHC zip files and exports 247 GIS layers to CSV and GeoJSON.

## Output Layout

```text
data/external/nhc/AL142024/
  downloads/
  shapefiles/
  download_manifest.json

data/processed/nhc/AL142024/
  csv/
  geojson/
  manifest.csv
  profile.json
```

Both directories are ignored by git. Rebuild them from the CLI when needed.

A committed copy of the non-image NHC data is kept under:

```text
data/reference/nhc/AL142024/
```

## Recommended Modeling Use

For each street-view sample in `Location.csv`, use `lon` and `lat` to derive hazard features from forecast products:

- distance to forecast storm center by advisory and lead time
- whether the point falls inside a forecast cone polygon
- whether the point falls inside 34, 50, or 64 kt wind-radii polygons
- nearest forecast advisory before landfall or before image-relevant impact time
- best-track distance and intensity for retrospective analysis only

Keep inference-time experiments restricted to forecast products issued before the target event time. Use best-track products for evaluation, retrospective analysis, or feature validation, not as future-event inputs.

## Official Sources

- NHC best-track GIS archive: https://www.nhc.noaa.gov/gis/archive_besttrack_results.php?id=al14&name=Hurricane+MILTON&year=2024
- NHC advisory forecast GIS archive: https://www.nhc.noaa.gov/gis/archive_forecast_results.php?id=al14&year=2024
- NHC Milton advisory archive: https://www.nhc.noaa.gov/archive/2024/MILTON.shtml
