# Ian Mapillary Good/Matched Subset Validation

Pre-event image embedding backbone: `dinov2_vitb14`.

## Subset Sizes

| Subset | Split | Mild | Moderate | Severe | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| good | train | 322 | 181 | 69 | 572 |
| good | val | 27 | 4 | 1 | 32 |
| good | test | 38 | 6 | 3 | 47 |
| matched | train | 444 | 272 | 81 | 797 |
| matched | val | 30 | 8 | 1 | 39 |
| matched | test | 38 | 8 | 4 | 50 |

## Main Test Comparison

| Subset | Source | Feature set | Model | n test | Macro-F1 | Balanced acc | Accuracy |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| good | post_disaster_crossviewgate | `post_disaster_street_only` | `street_only` | 47 | 0.7003 +/- 0.0313 | 0.7216 | 0.8596 |
| good | subset_fit_pre_event | `pre_mapillary_env_hazard_alphaearth` | `random_forest_balanced` | 47 | 0.6911 | 0.8304 | 0.7021 |
| good | post_disaster_crossviewgate | `post_disaster_crossview` | `crossview` | 47 | 0.6822 +/- 0.0578 | 0.6842 | 0.8638 |
| good | post_disaster_crossviewgate | `post_disaster_concat` | `concat` | 47 | 0.6648 +/- 0.0769 | 0.7105 | 0.8511 |
| good | existing_full_fit_nonstreet | `alphaearth_overhead` | `logistic_balanced` | 47 | 0.6337 | 0.7135 | 0.8723 |
| good | existing_full_fit_nonstreet | `hazard_alphaearth` | `logistic_balanced` | 47 | 0.6337 | 0.7135 | 0.8723 |
| good | existing_full_fit_nonstreet | `env_hazard_alphaearth` | `logistic_balanced` | 47 | 0.6337 | 0.7135 | 0.8723 |
| good | subset_fit_pre_event | `pre_mapillary_alphaearth` | `random_forest_balanced` | 47 | 0.5915 | 0.7749 | 0.6809 |
| good | subset_fit_pre_event | `pre_mapillary_image_deep` | `random_forest_balanced` | 47 | 0.4936 | 0.6637 | 0.6383 |
| good | post_disaster_crossviewgate | `post_disaster_remote_only` | `remote_only` | 47 | 0.4724 +/- 0.0977 | 0.5439 | 0.8085 |
| matched | post_disaster_crossviewgate | `post_disaster_crossview` | `crossview` | 50 | 0.7405 +/- 0.0279 | 0.7425 | 0.8640 |
| matched | post_disaster_crossviewgate | `post_disaster_street_only` | `street_only` | 50 | 0.7331 +/- 0.0207 | 0.7605 | 0.8560 |
| matched | subset_fit_pre_event | `pre_mapillary_alphaearth` | `random_forest_balanced` | 50 | 0.7079 | 0.7719 | 0.8000 |
| matched | post_disaster_crossviewgate | `post_disaster_concat` | `concat` | 50 | 0.6866 +/- 0.0509 | 0.7355 | 0.8400 |
| matched | subset_fit_pre_event | `pre_mapillary_image_deep` | `random_forest_balanced` | 50 | 0.6296 | 0.6974 | 0.7800 |
| matched | existing_full_fit_nonstreet | `alphaearth_overhead` | `logistic_balanced` | 50 | 0.5954 | 0.6996 | 0.8400 |
| matched | existing_full_fit_nonstreet | `hazard_alphaearth` | `logistic_balanced` | 50 | 0.5954 | 0.6996 | 0.8400 |
| matched | existing_full_fit_nonstreet | `env_hazard_alphaearth` | `logistic_balanced` | 50 | 0.5954 | 0.6996 | 0.8400 |
| matched | subset_fit_pre_event | `pre_mapillary_env_hazard_alphaearth` | `logistic_balanced` | 50 | 0.5277 | 0.5154 | 0.7800 |
| matched | post_disaster_crossviewgate | `post_disaster_remote_only` | `remote_only` | 50 | 0.5149 +/- 0.0450 | 0.5939 | 0.7920 |

## Notes

- `matched` includes all 886 Ian samples with a pre-event Mapillary best match; `good` keeps the 651 closest and view-aligned matches.
- The held-out test subset is small: 50 samples for `matched` and 47 for `good`, so macro-F1 is useful as a pilot readout but should be reported with this caveat.
- `post_disaster_*` rows are existing CrossViewGate full-Ian models rescored on the subset test samples; pre-event rows are frozen-image/tabular probes fit only within each Mapillary subset.
- Full non-street rows use the existing full-Ian logistic probes rescored on the same subset test samples.

## Output Tables

- `main_comparison.csv`: compact test comparison.
- `subset_fit_val_selected_test_metrics.csv`: subset-trained pre-event and tabular val-selected probes.
- `crossview_post_subset_summary.csv`: five-seed post-disaster image summaries.
- `existing_nonstreet_subset_metrics.csv`: full-fit Ian non-street probes rescored on each subset.
