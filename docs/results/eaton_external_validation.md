# Eaton Fire External Validation (Exploratory Cross-Hazard Case)

Consolidated: 2026-07-24. This note gathers the Eaton Fire (Altadena, 2025)
results that previously lived only in data-side summaries
(`data/reference/external_validation/eaton_alphaearth_2024/summary.md`,
`data/reference/external_validation/eaton_pre_mapillary/subset_validation/summary.md`)
so that the cross-hazard case has a reviewable narrative like the Ian docs.

**Framing:** per `response_status_20260716.md`, Eaton is an
*exploratory cross-hazard discussion case*, not a second primary validation
event. Labels are three structure-level classes (no/trace, repairable,
destroyed) with severe middle-class imbalance; macro-F1 is the primary score.

## Commands

```powershell
python scripts\eaton_alphaearth_validation.py
python scripts\eaton_mapillary_pre_event.py
python scripts\eaton_mapillary_subset_validation.py
```

## AlphaEarth (pre-event year 2024)

Linear probe (`logistic_balanced`) trained on `model_fit`, evaluated on the
frozen Eaton roles; RF overfits (`model_fit` 0.9953 vs `model_validation`
0.4273) so the linear probe is the reported row:

| Eval role | n | Macro-F1 |
| --- | ---: | ---: |
| study_development | 1,534 | 0.4825 |
| model_validation | 1,284 | 0.4497 |
| spatial_confirmation | 5,484 | 0.4367 |

Against the post-disaster field-image baseline (0.6856 +/- 0.0168), the
study-development AlphaEarth probe recovers **70.4%** — meaningfully weaker
than the hurricane cases (Milton 92.5%, Ian 87.5%).

## Pre-Event Mapillary

Retrieval: 2,244 / 13,523 samples matched (16.6%; 1,077 `good`), cutoff
2025-01-07. Matched-subset validation (`model_validation` role, n=320, the only
role with matched post-disaster predictions):

| Source | Feature set | Macro-F1 |
| --- | --- | ---: |
| post-disaster CrossViewGate | `remote_only` | 0.7481 +/- 0.0190 |
| post-disaster CrossViewGate | `street_only` | 0.6638 +/- 0.0191 |
| pre-event subset fit | `pre_mapillary_image_deep` | 0.5301 |
| pre-event subset fit | `pre_mapillary_alphaearth` | 0.5185 |
| pre-event subset fit | `alphaearth_overhead` | 0.4862 |

On the reserved `spatial_confirmation` role the pre-event probes drop further
(`pre_mapillary_image_deep` 0.4145, `alphaearth_overhead` 0.3813).

## Interpretation

1. **AlphaEarth transfer is hazard-dependent.** The pre-event overhead
   embedding carries real signal for wildfire (well above chance) but recovers
   only ~70% of the post-disaster baseline, versus ~88-93% for hurricanes.
   Structure-level burn severity depends on construction detail, defensible
   space, ember exposure, suppression, and fire progression — information an
   annual overhead embedding cannot carry.
2. **Pre-event ground imagery leads the pre-event families for wildfire**
   (0.5301 vs 0.4862 AlphaEarth on the matched role), the reverse of the
   hurricane ordering — consistent with wildfire vulnerability being visible at
   the structure scale (roof material, vegetation contact) rather than the
   neighborhood scale.
3. **Keep the exploratory framing.** Middle-class support is tiny, post-disaster
   baselines exist for only one role, and pre-event coverage is 16.6%. A
   publication-grade wildfire validation needs more matched pre-event imagery
   and labels.

## Output Files

```text
data/reference/external_validation/eaton_alphaearth_2024/            (metrics, predictions, run_profile, summary)
data/reference/external_validation/eaton_alphaearth_2024.csv
data/reference/external_validation/eaton_alphaearth_locations.csv
data/reference/external_validation/eaton_pre_mapillary/              (best_matches, profile, subset_validation/)
```

Local ignored caches:

```text
outputs/features/eaton_mapillary_pre_image_deep_embeddings.csv
data/external/eaton_mapillary_pre/images/
```
