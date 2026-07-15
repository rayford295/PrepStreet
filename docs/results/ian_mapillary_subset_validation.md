# Ian Mapillary Good/Matched Subset Validation

Run date: 2026-07-15. This experiment evaluates Hurricane Ian samples with
pre-event Mapillary coverage under two subsets:

- `good`: 651 samples with close, view-aligned pre-event imagery.
- `matched`: all 886 samples with any selected pre-event Mapillary counterpart.

The held-out test portions are small (`good`: 47, `matched`: 50), so this is a
pilot subset readout rather than a replacement for the full Ian external
validation.

## Protocol

| Component | Setting |
| --- | --- |
| Ian split | repaired spatial train/val/test |
| Pre-event image source | Mapillary, before 2022-09-28 |
| Pre-event image embedding | DINOv2 ViT-B/14 frozen embedding |
| Post-disaster image baseline | existing CrossViewGate repaired-spatial 5-seed predictions |
| Non-street baseline | existing full-Ian logistic probes rescored on the subset |
| Pre-event probes | trained within each subset using subset train, selected on subset val |

## Subset Sizes

| Subset | Train | Val | Test | Test label mix |
| --- | ---: | ---: | ---: | --- |
| `good` | 572 | 32 | 47 | 38 mild / 6 Moderate / 3 Severe |
| `matched` | 797 | 39 | 50 | 38 mild / 8 Moderate / 4 Severe |

## Main Test Results

| Subset | Source | Feature set | Macro-F1 |
| --- | --- | --- | ---: |
| `good` | post-disaster image | `street_only` | **0.7003 +/- 0.0313** |
| `good` | pre-event subset fit | `pre_mapillary_env_hazard_alphaearth` | **0.6911** |
| `good` | post-disaster image | `crossview` | 0.6822 +/- 0.0578 |
| `good` | AlphaEarth/full-Ian probe | `alphaearth_overhead` | 0.6337 |
| `good` | pre-event subset fit | `pre_mapillary_alphaearth` | 0.5915 |
| `good` | pre-event subset fit | `pre_mapillary_image_deep` | 0.4936 |
| `matched` | post-disaster image | `crossview` | **0.7405 +/- 0.0279** |
| `matched` | post-disaster image | `street_only` | **0.7331 +/- 0.0207** |
| `matched` | pre-event subset fit | `pre_mapillary_alphaearth` | **0.7079** |
| `matched` | pre-event subset fit | `pre_mapillary_image_deep` | 0.6296 |
| `matched` | AlphaEarth/full-Ian probe | `alphaearth_overhead` | 0.5954 |

## Interpretation

1. **The matched subset is not an easy failure case for pre-event signals.**
   In the `matched` subset, pre-event Mapillary + AlphaEarth reaches 0.7079
   macro-F1, close to the post-disaster street-only baseline of 0.7331.
2. **Strict `good` matching helps the full pre-event stack.** On the `good`
   subset, the pre-event image + env/hazard + AlphaEarth stack reaches 0.6911,
   nearly matching post-disaster street-only at 0.7003.
3. **AlphaEarth remains a strong non-street floor.** Rescoring the existing
   full-Ian AlphaEarth logistic probe on these same test subsets gives 0.6337
   for `good` and 0.5954 for `matched`.
4. **The caveat is sample size.** The test subsets contain only 47 and 50
   samples, with very few Severe examples. These results are best framed as
   evidence that a full Ian pre-street experiment is promising, not as a final
   standalone benchmark.

## Output Files

```text
data/reference/external_validation/ian_pre_mapillary/subset_validation/
```

Key tables:

- `main_comparison.csv`
- `subset_fit_val_selected_test_metrics.csv`
- `crossview_post_subset_summary.csv`
- `existing_nonstreet_subset_metrics.csv`
- `run_profile.json`

The DINOv2 embedding cache is local and ignored:

```text
outputs/features/ian_mapillary_pre_image_deep_embeddings.csv
```

Reproduction:

```powershell
python scripts\ian_mapillary_subset_validation.py
```
