# PrepStreet

**Live demo:** <https://rayford295.github.io/PrepStreet/> — pre-event street views, severity forecasts, AI-imagined post-storm scenes, and observed ground truth for six Horseshoe Beach cases (fully offline build: `prepstreet build-site-demo`).

PrepStreet is a research repository for preparedness-oriented street-view disaster analysis. The current image dataset is the bi-temporal Horseshoe Beach hurricane street-view collection. The repository also manages official NHC hurricane forecast and track products for Hurricane Milton (`AL142024`) as hazard context.

The long-term goal is to support models that can use pre-disaster ground-level visual evidence and pre-event hurricane forecast information to predict or generate plausible post-disaster damage scenarios before a future event occurs.

## Current Dataset Snapshot

Local dataset path:

```text
disaster-dataset-Yifan-all/Bi-temporal_hurricane
```

Observed local inventory:

| Item | Count |
| --- | ---: |
| Bi-temporal samples | 2,556 |
| PNG images | 5,112 |
| Metadata rows in `Location.csv` | 2,556 |
| `folder_0` samples | 657 |
| `folder_1` samples | 1,196 |
| `folder_2` samples | 703 |

The raw imagery is not committed to git. Keep it outside the repository, or place/symlink it under `data/raw/` locally. Use the CLI to generate reproducible manifests and validation reports.

Non-image reference data is committed under [data/reference](data/reference/README.md), including `Location.csv`, LLM/human annotation text, the Horseshoe Beach boundary shapefile, NHC Milton hazard products, OSM spatial context, Census/ACS tract context, spatial train/val/test splits, and street-segment risk aggregates.

Label policy: use `human_damage_perception` as the canonical severity target. The incorrect upstream severity field has been removed from the committed metadata and derived tables; generated modeling tables use `target_human_damage_perception`.

## Hurricane Forecast Data

NHC Milton 2024 GIS products are managed separately from the image dataset:

```powershell
prepstreet nhc-prepare `
  --storm-id AL142024 `
  --year 2024 `
  --raw-dir data/external/nhc/AL142024 `
  --processed-dir data/processed/nhc/AL142024 `
  --metadata-out metadata/nhc_al142024_profile.json
```

This downloads official NHC best-track, 5-day forecast track/cone, and forecast wind-radii zip files, then exports shapefile layers to CSV and GeoJSON. A committed copy of the non-image NHC data is kept under `data/reference/nhc/AL142024`; local rebuild outputs under `data/external` and `data/processed` remain ignored.

The expanded modeling context is also reproducible:

```powershell
prepstreet nhc-extended-prepare `
  --storm-id AL142024 `
  --year 2024 `
  --out data/reference/nhc/AL142024/extended `
  --metadata-out metadata/nhc_al142024_extended_profile.json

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

This adds NHC wind-speed probabilities, tropical-storm-force wind arrival GRIB2 files, storm-surge inundation GeoTIFF zip metadata, parsed peak-surge forecast ranges, OSM buildings/roads/water, NSI building inventory, USGS elevation, NLCD land-cover context, Census/ACS tract context, spatial splits, street-segment risk tables, label audits, and sample-level hazard/environmental modeling features.

## AlphaEarth Overhead Embeddings

AlphaEarth Foundations embeddings (DeepMind / Google Earth Engine,
`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`, 64-d at 10 m resolution) provide the
per-sample overhead context that advisory-scale hazard products cannot.
Extraction defaults to the **2023** annual embedding — the 2024 composite
integrates post-Milton scenes and is blocked by a leakage guard. Requires a
one-time `earthengine authenticate`:

```powershell
prepstreet alphaearth-prepare `
  --locations-csv data/reference/bi_temporal_hurricane/Location.csv `
  --out data/reference/spatial_context/sample_alphaearth_embeddings.csv `
  --year 2023 --ee-project <your-gee-project> `
  --metadata-out metadata/alphaearth_profile.json
```

When the output CSV exists, `run-experiments-v2` automatically adds three
feature sets (`alphaearth_overhead`, `image_deep_alphaearth`,
`image_deep_env_hazard_alphaearth`). Design, leakage rule, and reading guide:
[docs/alphaearth_integration.md](docs/alphaearth_integration.md).

## Quick Start

```powershell
cd "C:\Users\user\Documents\New project\PrepStreet"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

Create a dataset profile:

```powershell
prepstreet profile `
  --data-root "disaster-dataset-Yifan-all\Bi-temporal_hurricane" `
  --out metadata/dataset_profile.json
```

Build a training-ready manifest:

```powershell
prepstreet build-manifest `
  --data-root "disaster-dataset-Yifan-all\Bi-temporal_hurricane" `
  --out metadata/manifest.csv
```

Validate the local dataset:

```powershell
prepstreet validate `
  --data-root "disaster-dataset-Yifan-all\Bi-temporal_hurricane" `
  --out metadata/validation_report.json
```

Create a small visual QA contact sheet:

```powershell
prepstreet sample-grid `
  --data-root "disaster-dataset-Yifan-all\Bi-temporal_hurricane" `
  --out outputs/sample_grid.jpg `
  --samples-per-label 3
```

## Repository Layout

```text
PrepStreet/
  configs/                 # Dataset configuration templates
  data/                    # Local-only data landing area, ignored by git
  data/reference/          # Tracked non-image reference and derived context data
  docs/                    # Project management and modeling notes
  metadata/                # Small tracked profiles; generated manifests ignored
  scripts/                 # Thin command wrappers
  src/prepstreet/          # Reusable dataset management package
  tests/                   # Unit tests for dataset inventory logic
  DATASET.md               # Dataset card and data dictionary
  README.md                # Project overview and daily commands
```

## Main Workflows

1. Update `configs/dataset.example.yaml` when a new dataset copy or disaster case is added.
2. Run `prepstreet validate` before training or sharing derived metadata.
3. Generate `metadata/manifest.csv` for experiments instead of hard-coding image paths.
4. Store experiment outputs under `outputs/`, `runs/`, or `checkpoints/`; these are ignored by git.
5. Promote stable findings into `docs/` and small summary files under `metadata/`.

## Research Direction

**Canonical storyline (2026-10-10):** the 2027 extended abstract in [paper/abstract2027](paper/abstract2027/README.md) — two hurricanes (Milton, Ian) and a predict–generate–integrate framework. Later writing follows its framing and numbers. The current full manuscript is v7.1 (`paper/manuscript_v7.reviewed.md`, built to `paper/reports/2026-10-10_manuscript_v7.1.docx`), which follows the abstract: two research questions, Hurricanes Milton and Ian, Stage A predict → B generate → C integrate.

The project is organized around three tasks:

1. Damage severity prediction from pre-disaster imagery and hazard/spatial features.
2. Fine-grained semantic damage prediction, including trees, debris/trash, building damage, water/flooding, access disruption, and infrastructure impacts.
3. Preparedness-oriented damage scenario generation and street-segment risk mapping.

See [DATASET.md](DATASET.md) for the dataset card and [docs/modeling_plan.md](docs/modeling_plan.md) for the initial modeling roadmap.
Experiment summaries are tracked under [docs/results](docs/results/README.md).

