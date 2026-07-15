# Ian Non-Street Stack Validation

Protocol: train on `train`, use `val` for LR/RF model selection, report held-out `test`.
Pre-street imagery is intentionally deferred.

Existing post-disaster image baselines from the repaired spatial protocol:

| Input mode | Macro-F1 |
| --- | ---: |
| post-disaster `street_only` | 0.6500 +/- 0.0131 |
| post-disaster `remote_only` | 0.5825 +/- 0.0079 |
| post-disaster `concat` | 0.6599 +/- 0.0219 |
| post-disaster `crossview` | 0.6416 +/- 0.0401 |

## Val-Selected Test Metrics

| Feature set | Selected model | Val macro-F1 | Test macro-F1 | Balanced acc | Accuracy | F1 mild | F1 Moderate | F1 Severe |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| alphaearth_overhead | random_forest_balanced | 0.4696 | 0.5277 | 0.5350 | 0.5301 | 0.4975 | 0.5237 | 0.5620 |
| hazard_alphaearth | random_forest_balanced | 0.4507 | 0.5046 | 0.5104 | 0.5036 | 0.5026 | 0.4885 | 0.5226 |
| environmental_alphaearth | random_forest_balanced | 0.4541 | 0.5002 | 0.5021 | 0.4964 | 0.5196 | 0.4740 | 0.5071 |
| env_hazard_alphaearth | random_forest_balanced | 0.4562 | 0.4968 | 0.5046 | 0.4964 | 0.4873 | 0.4754 | 0.5278 |
| env_hazard | random_forest_balanced | 0.5125 | 0.4961 | 0.5027 | 0.4916 | 0.5583 | 0.4333 | 0.4966 |
| environmental_nsi | random_forest_balanced | 0.5002 | 0.4783 | 0.4876 | 0.4747 | 0.5525 | 0.3823 | 0.5000 |
| hazard_clean | random_forest_balanced | 0.3184 | 0.4201 | 0.4225 | 0.4241 | 0.5278 | 0.3907 | 0.3417 |

## Logistic Linear Probe On Test

| Feature set | Test macro-F1 | Balanced acc | Accuracy |
| --- | ---: | ---: | ---: |
| hazard_alphaearth | 0.5840 | 0.5883 | 0.5831 |
| alphaearth_overhead | 0.5687 | 0.5739 | 0.5663 |
| environmental_alphaearth | 0.5246 | 0.5438 | 0.5277 |
| env_hazard_alphaearth | 0.5244 | 0.5382 | 0.5277 |
| env_hazard | 0.4473 | 0.4625 | 0.4458 |
| environmental_nsi | 0.4038 | 0.4464 | 0.4217 |
| hazard_clean | 0.3389 | 0.3885 | 0.3663 |

## Feature Inventory

| Feature set | Columns | All-missing rows |
| --- | ---: | ---: |
| hazard_clean | 86 | 0 |
| environmental_nsi | 63 | 0 |
| alphaearth_overhead | 128 | 0 |
| env_hazard | 149 | 0 |
| hazard_alphaearth | 214 | 0 |
| environmental_alphaearth | 191 | 0 |
| env_hazard_alphaearth | 277 | 0 |
