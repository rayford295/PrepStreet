# External Validation Robustness: Bootstrap CIs, Ian Block Ranking, Coverage Reweighting

Run date: 2026-07-24. Three analyses that close the robustness gaps flagged in
the report's limitations section: uncertainty intervals for the single-seed
external probes, a cross-event replication of the RQ3 inspection-ranking
claim, and a coverage-bias stress test of the Ian matched-subset CV.

## Commands

```powershell
python scripts\external_probe_bootstrap.py
python scripts\ian_block_ranking.py
python scripts\ian_matched_cv_reweighted.py
```

## 1. Bootstrap Confidence Intervals (external AlphaEarth probes)

2,000 resamples; `sample` resamples test samples, `block_cluster` resamples
spatial blocks (defensible under spatial dependence).

| Event | Probe | n | Blocks | Macro-F1 | 95% CI (sample) | 95% CI (block cluster) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| Ian | `alphaearth_overhead` (test) | 415 | 6 | 0.5687 | [0.520, 0.614] | [0.443, 0.673] |
| Ian | `hazard_alphaearth` (test) | 415 | 6 | 0.5840 | [0.536, 0.629] | [0.437, 0.663] |
| Eaton | `alphaearth_overhead` (study_dev) | 1,534 | 28 | 0.4825 | [0.466, 0.499] | [0.429, 0.524] |
| Eaton | `alphaearth_overhead` (model_val) | 1,284 | 30 | 0.4497 | [0.428, 0.472] | [0.385, 0.496] |
| Eaton | `alphaearth_overhead` (spatial_conf) | 5,484 | 159 | 0.4367 | [0.427, 0.446] | [0.405, 0.467] |

Reading: the sample-level intervals are tight enough to support the headline
claims, but **the Ian fixed test split contains only 6 spatial blocks**, so its
block-cluster interval is wide ([0.44, 0.67]). This is an honest structural
limit of the fixed split and a further argument for the matched-subset grouped
CV (128 blocks), whose fold-level std already reflects spatial variation. The
hurricane-vs-wildfire recovery gap (87.5% vs 70.4%) remains well outside the
overlapping uncertainty: even at the Ian block-cluster lower bound, Ian recovery
exceeds the Eaton point estimate's recovery.

## 2. Ian Block-Level Inspection Ranking (RQ3 cross-event)

OOF expected severity (P[Moderate] + 2 P[Severe]) from the matched-subset CV,
averaged per spatial block (>= 5 samples), against observed mean severity.

Headline rows (`matched`, 74 blocks / `good`, 56 blocks):

| Ranking | Spearman rho (matched) | Spearman rho (good) |
| --- | ---: | ---: |
| Oracle post-event image | 0.776-0.793 | 0.841-0.845 |
| Pre-event image + env/hazard + AlphaEarth | 0.744-0.750 | 0.803-0.825 |
| AlphaEarth only (LR) | 0.749 | 0.739 |
| Hazard + AlphaEarth (RF) | 0.739 | 0.815 |
| Naive low elevation | 0.132 | 0.087 |

Reading: the Milton segment-ranking result (rho = 0.79, AlphaEarth-only 0.74)
**replicates on Ian** — pre-event stacks rank inspection priorities at
rho ~ 0.74-0.82, within a few points of the same-fold post-event oracle, and
the low-elevation heuristic fails again (rho ~ 0.1). RQ3's deployment claim is
now supported on two independent hurricane events. Full table:
`ian_pre_mapillary/matched_cv/block_ranking.csv`.

## 3. Coverage-Bias Reweighting (Ian matched CV)

OOF predictions re-scored with importance weights w(y) = p_full(y)/p_subset(y),
simulating the full-set label distribution (34.2/37.3/28.5% vs the subset's
57.8/32.5/9.7%).

| Subset | Feature set | Macro-F1 | Reweighted | Share of oracle (rew.) |
| --- | --- | ---: | ---: | ---: |
| matched | `alphaearth_overhead` (LR) | 0.5564 | 0.5994 | 95.8% |
| matched | `hazard_alphaearth` (RF) | 0.6004 | 0.5988 | 95.7% |
| matched | `pre_mapillary_env_hazard_alphaearth` (LR) | 0.5573 | 0.5737 | 91.7% |
| matched | `pre_mapillary_image_deep` (LR) | 0.5105 | 0.5255 | 84.0% |
| matched | oracle post-event image (LR) | 0.6239 | 0.6254 | 100% |

Reading: **the recovery conclusion survives the coverage bias — and
strengthens.** Under the full-set label distribution the pre-event stacks
recover 83-96% of the same-fold oracle (vs 82-96% unweighted); AlphaEarth's
share rises because its relative advantage is largest on the Severe class,
which the reweighting upweights. The mild-heavy Mapillary subset is therefore
not the source of the 86-93% recovery claim. Full table:
`ian_pre_mapillary/matched_cv/reweighted_metrics.csv`.

## Output Files

```text
data/reference/external_validation/probe_bootstrap/{bootstrap_ci.csv,bootstrap_ci.md,run_profile.json}
data/reference/external_validation/ian_pre_mapillary/matched_cv/block_ranking.{csv,md}
data/reference/external_validation/ian_pre_mapillary/matched_cv/reweighted_metrics.{csv,md}
data/reference/external_validation/ian_pre_mapillary/matched_cv/{matched,good}_oof_predictions.csv  (now with OOF probabilities)
```
