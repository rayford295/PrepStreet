# Initial Baseline Results

Run id:

```text
baseline_initial_full
```

Local output directory:

```text
outputs/experiments/baseline_initial_full
```

Command:

```powershell
prepstreet run-baselines `
  --data-root "disaster-dataset-Yifan-all\Bi-temporal_hurricane" `
  --out outputs\experiments\baseline_initial_full `
  --image-feature-cache outputs\features\pre_image_handcrafted_features.csv
```

## Data And Splits

The run used the committed spatial splits: 1,789 train, 383 validation, and 384 test samples. The severity target is `human_damage_perception`, with 657 mild, 1,196 Moderate, and 703 Severe samples.

## Feature Groups

- `image_handcrafted`: CPU features from pre-disaster images only, including RGB/grayscale histograms, channel statistics, gradient statistics, block color summaries, and a low-resolution thumbnail vector.
- `environmental_nsi`: NSI structure features, USGS 3DEP elevation, and NLCD 2023 tree canopy / impervious surface / land-cover features.
- `hazard`: NHC forecast track distance, wind-radii coverage, forecast cone coverage, WSP contours, and available peak-surge status features.
- `image_environmental`: concatenated image and environmental/NSI features.
- `image_environmental_hazard`: concatenated image, environmental/NSI, and hazard features.

## Severity Classification

Validation-selected models by feature group:

| Feature set | Validation-selected model | Val macro-F1 | Test macro-F1 | Test balanced accuracy |
| --- | --- | ---: | ---: | ---: |
| Environmental/NSI | Random forest | 0.4928 | 0.5251 | 0.5188 |
| Hazard | Random forest | 0.4651 | 0.4276 | 0.4415 |
| Image + environmental | Logistic regression | 0.4512 | 0.4288 | 0.4379 |
| Image + environmental + hazard | Logistic regression | 0.4427 | 0.4405 | 0.4476 |
| Image handcrafted | Logistic regression | 0.4208 | 0.4339 | 0.4540 |
| Majority baseline | Most frequent class | 0.2115 | 0.2335 | 0.3333 |

Test-only inspection shows random forest models were stronger for image-based feature groups:

| Feature set | Model | Test accuracy | Test macro-F1 | Test balanced accuracy |
| --- | --- | ---: | ---: | ---: |
| Image handcrafted | Random forest | 0.6667 | 0.5903 | 0.5827 |
| Image + environmental | Random forest | 0.6953 | 0.6098 | 0.5922 |
| Image + environmental + hazard | Random forest | 0.6979 | 0.6136 | 0.6020 |

Because model selection should be based on validation metrics, the random-forest test gains should be treated as a signal for repeated-split or cross-validation follow-up rather than as the final selected result.

## Semantic Regression

Best test rows by feature group and target:

| Target | Feature set | Model | Test MAE | Test R2 |
| --- | --- | --- | ---: | ---: |
| building | Image + environmental | Random forest | 14.8469 | 0.1686 |
| trees | Image + environmental | Random forest | 7.7257 | -0.2108 |
| trash | Image + environmental | Dummy mean | 7.8495 | -0.2697 |
| water | Image + environmental | Dummy mean | 9.2877 | -0.1075 |
| building | Image handcrafted | Random forest | 17.8596 | -0.1704 |
| trees | Image handcrafted | Random forest | 8.3781 | -0.4076 |

The environmental/NSI feature group improves building-damage regression and slightly improves tree-damage regression. Trash and water scores remain weak in this lightweight baseline.

## Hazard Diagnostics

The run confirms the single-event design issue found during data review: 44 of 48 hazard feature columns are constant across all 2,556 samples. The only non-constant forecast-time feature is `forecast_min_distance_km`, ranging from 167.875 km to 168.591 km. The other non-constant columns are best-track evaluation-only fields.

Interpret hazard-only models as global storm-condition checks for this single event, not as evidence that hurricane forecast variables explain within-community damage differences. For point-level discrimination, the current dataset relies primarily on pre-disaster imagery and environmental/NSI features.

## Output Files

```text
outputs/experiments/baseline_initial_full/classification_metrics.csv
outputs/experiments/baseline_initial_full/classification_predictions.csv
outputs/experiments/baseline_initial_full/semantic_regression_metrics.csv
outputs/experiments/baseline_initial_full/semantic_regression_predictions.csv
outputs/experiments/baseline_initial_full/hazard_feature_variation.csv
outputs/experiments/baseline_initial_full/summary.md
outputs/features/pre_image_handcrafted_features.csv
```
