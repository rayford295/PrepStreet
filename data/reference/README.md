# Tracked Reference Data

This directory contains non-image data that is safe to keep in the repository.

## Contents

```text
data/reference/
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
```

Raw street-view PNG files are intentionally not included. They remain in the local dataset root:

```text
disaster-dataset-Yifan-all/Bi-temporal_hurricane
```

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

