# AlphaEarth API Usage

This repository uses Google Earth Engine to sample AlphaEarth Foundations
annual embeddings for pre-disaster damage validation experiments.

## Earth Engine Project

Project used for the local AlphaEarth runs:

```text
Project ID: extended-acumen-502205-v5
Project number: 890743338207
```

The project must have:

1. Google Earth Engine API enabled.
2. Earth Engine project registration completed.
3. Local OAuth credentials created with `earthengine authenticate`.

Set the default project locally:

```powershell
earthengine set_project extended-acumen-502205-v5
```

Do not commit Earth Engine credentials. The local credential file remains:

```text
%USERPROFILE%\.config\earthengine\credentials
```

## AlphaEarth Dataset

Earth Engine dataset:

```text
GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL
```

Band schema:

```text
A00 ... A63
```

The external-validation scripts export 128 features per sample:

1. 64 point-sampled AlphaEarth dimensions.
2. 64 neighborhood-mean dimensions from a 30 m buffer.

## Leakage Rule

Use annual embeddings strictly before the disaster event year for
pre-disaster validation.

| Dataset / event | Event year | Main AlphaEarth year | Note |
| --- | ---: | ---: | --- |
| CVIAN / Ian | 2022 | 2021 | 2022+ is leakage-probe only |
| PrepStreet / Milton | 2024 | 2023 | 2024+ is leakage-probe only |
| Eaton / Altadena wildfire | 2025 | 2024 | 2024 is pre-event |

## Reproduction Commands

The reusable splits, sampled AlphaEarth features, predictions, and summaries
are tracked under `data/reference/external_validation/`, so the validation
commands below can run without re-querying Earth Engine:

```powershell
python scripts\ian_alphaearth_validation.py
python scripts\eaton_alphaearth_validation.py
```

To refresh the AlphaEarth samples from Earth Engine:

```powershell
earthengine set_project extended-acumen-502205-v5

python scripts\ian_alphaearth_validation.py `
  --extract `
  --ee-project extended-acumen-502205-v5 `
  --force-extract

python scripts\eaton_alphaearth_validation.py `
  --extract `
  --ee-project extended-acumen-502205-v5 `
  --force-extract
```

## Tracked AlphaEarth Artifacts

The following reusable artifacts are intentionally tracked in this private
repository:

```text
data/reference/external_validation/ian_hurricane_original/
data/reference/external_validation/eaton_component_direction_v1/
data/reference/external_validation/ian_alphaearth_2021.csv
data/reference/external_validation/ian_alphaearth_locations.csv
data/reference/external_validation/eaton_alphaearth_2024.csv
data/reference/external_validation/eaton_alphaearth_locations.csv
data/reference/external_validation/ian_alphaearth_2021/
data/reference/external_validation/eaton_alphaearth_2024/
data/reference/external_validation/alphaearth_post_street_comparison/
```

The OAuth credential file and local Google account tokens remain untracked.

## Result Summary

The post-disaster street-view benchmark comparison is documented in
`docs/results/alphaearth_external_validation.md`.
