# Ian Matched CV Under Full-Set Label Reweighting

OOF predictions re-scored with importance weights w(y) = p_full(y) / p_subset(y)
(full set: 34.2% mild / 37.3% Moderate / 28.5% Severe). `share of oracle` uses the
best oracle row within each subset under the same weighting.

| Subset | Feature set | Model | Macro-F1 | Reweighted | Share of oracle (rew.) |
| --- | --- | --- | ---: | ---: | ---: |
| good | `oracle_post_image_deep` | `logistic_balanced` | 0.6906 | 0.6877 | 100.0% |
| good | `oracle_post_image_deep` | `random_forest_balanced` | 0.6808 | 0.6605 | 96.0% |
| good | `hazard_alphaearth` | `random_forest_balanced` | 0.6423 | 0.6410 | 93.2% |
| good | `alphaearth_overhead` | `random_forest_balanced` | 0.6252 | 0.6320 | 91.9% |
| good | `pre_mapillary_env_hazard_alphaearth` | `random_forest_balanced` | 0.6290 | 0.6060 | 88.1% |
| good | `pre_mapillary_image_deep` | `random_forest_balanced` | 0.6191 | 0.5951 | 86.5% |
| good | `pre_mapillary_alphaearth` | `random_forest_balanced` | 0.6114 | 0.5915 | 86.0% |
| good | `pre_mapillary_env_hazard_alphaearth` | `logistic_balanced` | 0.5893 | 0.5910 | 85.9% |
| good | `pre_mapillary_alphaearth` | `logistic_balanced` | 0.5764 | 0.5783 | 84.1% |
| good | `pre_mapillary_image_deep` | `logistic_balanced` | 0.5778 | 0.5749 | 83.6% |
| good | `alphaearth_overhead` | `logistic_balanced` | 0.5330 | 0.5723 | 83.2% |
| good | `hazard_alphaearth` | `logistic_balanced` | 0.5360 | 0.5690 | 82.7% |
| matched | `oracle_post_image_deep` | `logistic_balanced` | 0.6239 | 0.6254 | 100.0% |
| matched | `oracle_post_image_deep` | `random_forest_balanced` | 0.6223 | 0.6095 | 97.5% |
| matched | `alphaearth_overhead` | `logistic_balanced` | 0.5564 | 0.5994 | 95.8% |
| matched | `hazard_alphaearth` | `random_forest_balanced` | 0.6004 | 0.5988 | 95.7% |
| matched | `hazard_alphaearth` | `logistic_balanced` | 0.5382 | 0.5893 | 94.2% |
| matched | `pre_mapillary_env_hazard_alphaearth` | `logistic_balanced` | 0.5573 | 0.5737 | 91.7% |
| matched | `alphaearth_overhead` | `random_forest_balanced` | 0.5564 | 0.5601 | 89.5% |
| matched | `pre_mapillary_alphaearth` | `logistic_balanced` | 0.5401 | 0.5571 | 89.1% |
| matched | `pre_mapillary_env_hazard_alphaearth` | `random_forest_balanced` | 0.5550 | 0.5323 | 85.1% |
| matched | `pre_mapillary_alphaearth` | `random_forest_balanced` | 0.5562 | 0.5319 | 85.0% |
| matched | `pre_mapillary_image_deep` | `logistic_balanced` | 0.5105 | 0.5255 | 84.0% |
| matched | `pre_mapillary_image_deep` | `random_forest_balanced` | 0.5459 | 0.5187 | 82.9% |
