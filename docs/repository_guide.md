# Repository Guide

This guide is for day-to-day maintenance of the PrepStreet repository.

## Data Policy

Keep raw imagery and large derived files out of git. The repository should track:

- source code
- configuration templates
- small aggregate metadata summaries
- documentation
- tests

The repository should not track:

- raw PNG image pairs
- shapefile sidecar files unless explicitly cleared for redistribution
- generated visual contact sheets
- model checkpoints
- experiment logs

## Daily Commands

Validate the dataset before experiments:

```powershell
prepstreet validate --data-root "<Bi-temporal_hurricane>"
```

Regenerate the manifest:

```powershell
prepstreet build-manifest --data-root "<Bi-temporal_hurricane>" --out metadata/manifest.csv
```

Regenerate the public profile:

```powershell
prepstreet profile --data-root "<Bi-temporal_hurricane>" --out metadata/dataset_profile.json
```

Run tests:

```powershell
pytest
```

## Adding A New Disaster Case

1. Place the new raw data outside git or under `data/raw/<case-name>/`.
2. Add a new config file under `configs/`.
3. Run `prepstreet profile` and `prepstreet validate`.
4. Write a short dataset note under `docs/`.
5. Keep generated manifests out of git unless they are intentionally anonymized and path-free.

## Experiment Naming

Use concise experiment names with date, model, and target:

```text
2026-07-03_resnet50_human-damage
2026-07-03_clip_semantic-scores
2026-07-03_diffusion_post-view-generation
```

Keep final tables or figures in `docs/` only after they are stable enough to explain.

