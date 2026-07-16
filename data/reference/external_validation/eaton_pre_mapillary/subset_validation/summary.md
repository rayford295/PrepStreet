# Eaton Mapillary Good/Matched Subset Validation

Pre-event image embedding backbone: `dinov2_vitb14`.

## Subset Sizes

| Subset | Role | No/trace | Repairable | Destroyed | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| good | model_fit | 364 | 6 | 134 | 504 |
| good | model_validation | 90 | 5 | 75 | 170 |
| good | spatial_confirmation | 290 | 7 | 106 | 403 |
| matched | model_fit | 736 | 13 | 323 | 1072 |
| matched | model_validation | 176 | 6 | 138 | 320 |
| matched | spatial_confirmation | 562 | 11 | 279 | 852 |

## Model-Validation Comparison

This role is the only Eaton role with existing post-disaster image predictions for the matched samples.

| Subset | Source | Feature set | Model | n | Macro-F1 | Balanced acc | Accuracy |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| good | post_disaster_crossviewgate | `post_disaster_remote_only` | `remote_only` | 170 | 0.7465 +/- 0.0166 | 0.8012 | 0.9282 |
| good | post_disaster_crossviewgate | `post_disaster_street_only` | `street_only` | 170 | 0.6658 +/- 0.0243 | 0.6742 | 0.9071 |
| good | subset_fit_pre_event | `pre_mapillary_image_deep` | `logistic_balanced` | 170 | 0.5068 | 0.5133 | 0.7529 |
| good | subset_fit_pre_event | `alphaearth_overhead` | `logistic_balanced` | 170 | 0.4793 | 0.4844 | 0.7059 |
| good | subset_fit_pre_event | `pre_mapillary_alphaearth` | `logistic_balanced` | 170 | 0.4773 | 0.4830 | 0.7059 |
| good | existing_full_fit_alphaearth | `alphaearth_overhead` | `logistic_balanced` | 170 | 0.4642 | 0.4859 | 0.6294 |
| matched | post_disaster_crossviewgate | `post_disaster_remote_only` | `remote_only` | 320 | 0.7481 +/- 0.0190 | 0.8269 | 0.9475 |
| matched | post_disaster_crossviewgate | `post_disaster_street_only` | `street_only` | 320 | 0.6638 +/- 0.0191 | 0.6813 | 0.9206 |
| matched | subset_fit_pre_event | `pre_mapillary_image_deep` | `logistic_balanced` | 320 | 0.5301 | 0.5312 | 0.7844 |
| matched | subset_fit_pre_event | `pre_mapillary_alphaearth` | `random_forest_balanced` | 320 | 0.5185 | 0.5211 | 0.7781 |
| matched | subset_fit_pre_event | `alphaearth_overhead` | `logistic_balanced` | 320 | 0.4862 | 0.4870 | 0.7219 |
| matched | existing_full_fit_alphaearth | `alphaearth_overhead` | `logistic_balanced` | 320 | 0.4443 | 0.5033 | 0.6000 |

## Spatial Confirmation

No post-disaster image baseline predictions are available for this reserved spatial role, so this table reports pre-event methods only.

| Subset | Source | Feature set | Model | n | Macro-F1 | Balanced acc | Accuracy |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| good | subset_fit_pre_event | `pre_mapillary_image_deep` | `logistic_balanced` | 403 | 0.4299 | 0.4243 | 0.7395 |
| good | subset_fit_pre_event | `alphaearth_overhead` | `logistic_balanced` | 403 | 0.4024 | 0.4118 | 0.6551 |
| good | subset_fit_pre_event | `pre_mapillary_alphaearth` | `logistic_balanced` | 403 | 0.3804 | 0.3799 | 0.6824 |
| good | existing_full_fit_alphaearth | `alphaearth_overhead` | `logistic_balanced` | 403 | 0.3503 | 0.3252 | 0.6030 |
| matched | subset_fit_pre_event | `pre_mapillary_image_deep` | `logistic_balanced` | 852 | 0.4145 | 0.4114 | 0.6808 |
| matched | subset_fit_pre_event | `alphaearth_overhead` | `logistic_balanced` | 852 | 0.3813 | 0.3917 | 0.6103 |
| matched | subset_fit_pre_event | `pre_mapillary_alphaearth` | `random_forest_balanced` | 852 | 0.3537 | 0.3746 | 0.6890 |
| matched | existing_full_fit_alphaearth | `alphaearth_overhead` | `logistic_balanced` | 852 | 0.3520 | 0.3221 | 0.5505 |

## Notes

- `matched` includes all Eaton samples with a pre-event Mapillary best match; `good` keeps matches within 50 m.
- Eaton is treated as a cross-hazard discussion case, not a second primary hurricane validation event.
- Existing post-disaster rows are CrossViewGate models trained on full Eaton `model_fit` and rescored on matched `model_validation` samples.
- Subset-fit rows train only on matched `model_fit`, select LR/RF by `model_validation`, and then report the same selected model on `spatial_confirmation`.
- Middle-class support is very small in the matched wildfire subset, so macro-F1 should be read with the class counts above.

## Output Tables

- `model_validation_comparison.csv`: direct matched-subset comparison with post-disaster baselines.
- `spatial_confirmation_pre_event.csv`: pre-event methods on the reserved spatial-confirmation role.
- `subset_fit_val_selected_metrics.csv`: all roles for the validation-selected subset-fit models.
- `post_baseline_subset_summary.csv`: five-seed post-disaster image summaries on matched model-validation samples.
