# PrepStreet

PrepStreet is a research repository for preparedness-oriented street-view disaster analysis. The current dataset focuses on bi-temporal hurricane imagery from Horseshoe Beach, Florida, using pre-disaster street-view images, observed post-disaster street-view images, damage labels, semantic damage scores, and location metadata.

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

The project is organized around three tasks:

1. Damage severity prediction from pre-disaster imagery and hazard/spatial features.
2. Fine-grained semantic damage prediction, including trees, debris/trash, building damage, water/flooding, access disruption, and infrastructure impacts.
3. Preparedness-oriented damage scenario generation and street-segment risk mapping.

See [DATASET.md](DATASET.md) for the dataset card and [docs/modeling_plan.md](docs/modeling_plan.md) for the initial modeling roadmap.

