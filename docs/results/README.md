# Results Log

This directory records experiment outputs in a lightweight, reviewable format. Large prediction tables and feature caches stay under local `outputs/` and are not committed.

## Directory Pattern

```text
docs/results/
  README.md
  YYYYMMDD_short_run_name.md

outputs/
  experiments/
    <run_id>/
      summary.md
      run_profile.json
      classification_metrics.csv
      classification_predictions.csv
      semantic_regression_metrics.csv
      semantic_regression_predictions.csv
      hazard_feature_variation.csv
  features/
    <feature_cache>.csv
```

## Current Runs

| Date | Run | Summary | Local output directory | Status |
| --- | --- | --- | --- | --- |
| 2026-07-03 | `baseline_initial_full` | [20260703_initial_baselines.md](20260703_initial_baselines.md) | `outputs/experiments/baseline_initial_full` | Completed |
| 2026-07-15 | `alphaearth_external_validation` | [alphaearth_external_validation.md](alphaearth_external_validation.md) | `data/reference/external_validation` | Completed |
| 2026-07-15 | `ian_nonstreet_stack_validation` | [ian_nonstreet_stack_validation.md](ian_nonstreet_stack_validation.md) | `data/reference/external_validation/ian_full_stack/nonstreet_stack` | Completed |
| 2026-07-15 | `ian_mapillary_subset_validation` | [ian_mapillary_subset_validation.md](ian_mapillary_subset_validation.md) | `data/reference/external_validation/ian_pre_mapillary/subset_validation` | Completed |
| 2026-07-24 | `ian_mapillary_matched_cv` | [ian_mapillary_matched_cv.md](ian_mapillary_matched_cv.md) | `data/reference/external_validation/ian_pre_mapillary/matched_cv` | Completed |
| 2026-07-24 | `eaton_external_validation` | [eaton_external_validation.md](eaton_external_validation.md) | `data/reference/external_validation/eaton_alphaearth_2024` | Completed |
| 2026-07-24 | `external_validation_robustness` | [external_validation_robustness.md](external_validation_robustness.md) | `data/reference/external_validation/probe_bootstrap`, `ian_pre_mapillary/matched_cv` | Completed |
| 2026-11-30 | `robustness_spatial_crossevent` | [robustness_spatial_crossevent.md](robustness_spatial_crossevent.md) | printed by `scripts/robustness_*.py` (tracked inputs only) | Completed |
| 2026-12-30 | `lead_time_and_few_label_transfer` | [lead_time_and_few_label_transfer.md](lead_time_and_few_label_transfer.md) | `data/reference/lead_time`, `data/reference/few_label_transfer` | Completed |

## What Gets Committed

- Experiment purpose, command, data split, target definition, and feature groups.
- Key validation/test metrics.
- Interpretation notes, especially known design constraints.
- Paths to full local artifacts.

## What Stays Local

- Per-sample prediction CSVs.
- Cached image features.
- Large model checkpoints or training logs.
- Any raw street-view imagery.

## Next Result Entries

Use one Markdown file per run. Recommended sections:

```text
# <Run Name>

## Command
## Data And Splits
## Feature Groups
## Severity Classification
## Semantic Regression
## Hazard Or Spatial Diagnostics
## Interpretation
## Output Files
```
