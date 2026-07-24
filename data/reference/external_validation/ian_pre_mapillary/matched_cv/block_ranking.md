# Ian Block-Level Inspection Ranking

OOF expected severity (P[Moderate] + 2 P[Severe]) averaged per spatial block (blocks with >= 5 samples), compared with observed mean severity. Same design as the Milton street-segment utility analysis.

| Subset | Ranking | Model | Blocks | Spearman rho | Top-5 hit | Top-10 hit | Hotspot Jaccard |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| good | `oracle_post_image_deep` | `logistic_balanced` | 56 | 0.8449 | 0.80 | 0.80 | 0.69 |
| good | `oracle_post_image_deep` | `random_forest_balanced` | 56 | 0.8414 | 0.60 | 0.90 | 0.69 |
| good | `pre_mapillary_env_hazard_alphaearth` | `random_forest_balanced` | 56 | 0.8249 | 0.60 | 0.80 | 0.69 |
| good | `hazard_alphaearth` | `random_forest_balanced` | 56 | 0.8150 | 0.60 | 0.70 | 0.57 |
| good | `pre_mapillary_alphaearth` | `random_forest_balanced` | 56 | 0.8114 | 0.40 | 0.80 | 0.57 |
| good | `pre_mapillary_env_hazard_alphaearth` | `logistic_balanced` | 56 | 0.8030 | 0.60 | 0.90 | 0.69 |
| good | `pre_mapillary_image_deep` | `random_forest_balanced` | 56 | 0.7911 | 0.60 | 0.70 | 0.47 |
| good | `alphaearth_overhead` | `random_forest_balanced` | 56 | 0.7821 | 0.40 | 0.70 | 0.47 |
| good | `hazard_alphaearth` | `logistic_balanced` | 56 | 0.7820 | 0.60 | 0.70 | 0.57 |
| good | `pre_mapillary_image_deep` | `logistic_balanced` | 56 | 0.7721 | 0.60 | 0.90 | 0.69 |
| good | `pre_mapillary_alphaearth` | `logistic_balanced` | 56 | 0.7720 | 0.60 | 0.80 | 0.69 |
| good | `alphaearth_overhead` | `logistic_balanced` | 56 | 0.7389 | 0.60 | 0.60 | 0.47 |
| good | `naive_low_elevation` | `-` | 56 | 0.0868 | 0.00 | 0.30 | 0.22 |
| matched | `oracle_post_image_deep` | `random_forest_balanced` | 74 | 0.7926 | 0.60 | 0.80 | 0.67 |
| matched | `oracle_post_image_deep` | `logistic_balanced` | 74 | 0.7760 | 0.40 | 0.80 | 0.76 |
| matched | `pre_mapillary_alphaearth` | `logistic_balanced` | 74 | 0.7662 | 0.60 | 0.60 | 0.58 |
| matched | `pre_mapillary_env_hazard_alphaearth` | `random_forest_balanced` | 74 | 0.7503 | 0.80 | 0.80 | 0.50 |
| matched | `alphaearth_overhead` | `logistic_balanced` | 74 | 0.7493 | 0.40 | 0.70 | 0.58 |
| matched | `pre_mapillary_env_hazard_alphaearth` | `logistic_balanced` | 74 | 0.7445 | 0.60 | 0.70 | 0.58 |
| matched | `pre_mapillary_alphaearth` | `random_forest_balanced` | 74 | 0.7395 | 0.60 | 0.80 | 0.58 |
| matched | `hazard_alphaearth` | `random_forest_balanced` | 74 | 0.7389 | 0.60 | 0.80 | 0.58 |
| matched | `pre_mapillary_image_deep` | `logistic_balanced` | 74 | 0.7366 | 0.60 | 0.80 | 0.50 |
| matched | `pre_mapillary_image_deep` | `random_forest_balanced` | 74 | 0.7343 | 0.80 | 0.80 | 0.50 |
| matched | `hazard_alphaearth` | `logistic_balanced` | 74 | 0.7096 | 0.40 | 0.80 | 0.43 |
| matched | `alphaearth_overhead` | `random_forest_balanced` | 74 | 0.7002 | 0.20 | 0.60 | 0.58 |
| matched | `naive_low_elevation` | `-` | 74 | 0.1319 | 0.00 | 0.20 | 0.20 |
