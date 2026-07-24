# Ian Mapillary Matched-Subset Grouped CV

Protocol: 5-fold GroupKFold by `spatial_block_id` within each Mapillary
coverage subset; per-fold macro-F1 mean +/- std plus pooled out-of-fold (OOF)
metrics. Image embedding backbone: `dinov2_vitb14`. `oracle_post_image_deep` is the
frozen post-disaster image probe evaluated on the same folds (ceiling reference,
never a pre-event input).

## Subset Sizes

| Subset | mild | Moderate | Severe | Total |
| --- | ---: | ---: | ---: | ---: |
| good | 387 | 191 | 73 | 651 |
| matched | 512 | 288 | 86 | 886 |

## `good` Subset Results

| Feature set | Model | Macro-F1 (fold mean +/- std) | OOF macro-F1 | OOF per-class F1 (mild/Mod/Sev) |
| --- | --- | --- | ---: | --- |
| `oracle_post_image_deep` | `logistic_balanced` | 0.6791 +/- 0.0819 | 0.6906 | 0.84 / 0.55 / 0.68 |
| `oracle_post_image_deep` | `random_forest_balanced` | 0.6718 +/- 0.0369 | 0.6808 | 0.85 / 0.54 / 0.66 |
| `hazard_alphaearth` | `random_forest_balanced` | 0.6287 +/- 0.0548 | 0.6423 | 0.79 / 0.52 / 0.62 |
| `pre_mapillary_env_hazard_alphaearth` | `random_forest_balanced` | 0.6170 +/- 0.0838 | 0.6290 | 0.83 / 0.50 / 0.55 |
| `alphaearth_overhead` | `random_forest_balanced` | 0.6151 +/- 0.0635 | 0.6252 | 0.77 / 0.52 / 0.58 |
| `pre_mapillary_image_deep` | `random_forest_balanced` | 0.6105 +/- 0.0757 | 0.6191 | 0.83 / 0.51 / 0.51 |
| `pre_mapillary_alphaearth` | `random_forest_balanced` | 0.6052 +/- 0.0854 | 0.6114 | 0.82 / 0.49 / 0.52 |
| `pre_mapillary_env_hazard_alphaearth` | `logistic_balanced` | 0.5816 +/- 0.0416 | 0.5893 | 0.79 / 0.48 / 0.50 |
| `pre_mapillary_image_deep` | `logistic_balanced` | 0.5798 +/- 0.0421 | 0.5778 | 0.77 / 0.48 / 0.49 |
| `pre_mapillary_alphaearth` | `logistic_balanced` | 0.5768 +/- 0.0487 | 0.5764 | 0.77 / 0.50 / 0.46 |
| `hazard_alphaearth` | `logistic_balanced` | 0.5306 +/- 0.0621 | 0.5360 | 0.72 / 0.46 / 0.43 |
| `alphaearth_overhead` | `logistic_balanced` | 0.5306 +/- 0.0711 | 0.5330 | 0.71 / 0.45 / 0.44 |

## `matched` Subset Results

| Feature set | Model | Macro-F1 (fold mean +/- std) | OOF macro-F1 | OOF per-class F1 (mild/Mod/Sev) |
| --- | --- | --- | ---: | --- |
| `oracle_post_image_deep` | `logistic_balanced` | 0.6028 +/- 0.0593 | 0.6239 | 0.79 / 0.54 / 0.54 |
| `oracle_post_image_deep` | `random_forest_balanced` | 0.5868 +/- 0.0796 | 0.6223 | 0.77 / 0.53 / 0.56 |
| `hazard_alphaearth` | `random_forest_balanced` | 0.5616 +/- 0.0854 | 0.6004 | 0.72 / 0.48 / 0.60 |
| `pre_mapillary_env_hazard_alphaearth` | `logistic_balanced` | 0.5431 +/- 0.0510 | 0.5573 | 0.73 / 0.47 / 0.48 |
| `alphaearth_overhead` | `logistic_balanced` | 0.5388 +/- 0.0726 | 0.5564 | 0.70 / 0.49 / 0.47 |
| `pre_mapillary_alphaearth` | `random_forest_balanced` | 0.5333 +/- 0.0968 | 0.5562 | 0.76 / 0.49 / 0.42 |
| `pre_mapillary_env_hazard_alphaearth` | `random_forest_balanced` | 0.5301 +/- 0.0926 | 0.5550 | 0.76 / 0.48 / 0.43 |
| `pre_mapillary_alphaearth` | `logistic_balanced` | 0.5284 +/- 0.0401 | 0.5401 | 0.71 / 0.49 / 0.42 |
| `alphaearth_overhead` | `random_forest_balanced` | 0.5242 +/- 0.0947 | 0.5564 | 0.70 / 0.50 / 0.47 |
| `hazard_alphaearth` | `logistic_balanced` | 0.5236 +/- 0.0431 | 0.5382 | 0.71 / 0.48 / 0.43 |
| `pre_mapillary_image_deep` | `random_forest_balanced` | 0.5202 +/- 0.0948 | 0.5459 | 0.76 / 0.45 / 0.43 |
| `pre_mapillary_image_deep` | `logistic_balanced` | 0.4925 +/- 0.0533 | 0.5105 | 0.69 / 0.44 / 0.40 |

## Notes

- All rows are fit within the coverage subset only; nothing is transferred from
  the full-Ian fixed split, so these numbers replace the pilot n=47/50 test
  readout of `ian_mapillary_subset_validation.py` with a fully-powered estimate.
- `oracle_post_image_deep` uses the same frozen-probe design as the Milton
  oracle: DINOv2 embeddings of the observed post-disaster street-view image.
- Pre-event Mapillary coverage is 21.7% of the full Ian set; conclusions apply
  to the covered subset and coverage bias should be reported alongside.
