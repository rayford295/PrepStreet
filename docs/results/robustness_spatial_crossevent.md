# Robustness: Rank Intervals, Coordinates Baseline, Region-Blocked CV, Cross-Event Transfer

Run date: 2026-11-30. Four checks added for the 2026-11-30 manuscript revision
(Section 5.4, Table 8; Table 7 since the 2026-12-30 revision). Table numbers below
follow the 2026-11-30 manuscript. All use tracked data under `data/reference/`, AlphaEarth
features (point vector plus 30-m neighborhood mean, 128 dimensions), and one
random seed.

## Commands

```bash
python scripts/robustness_rank_ci_crossevent.py   # rank intervals, coordinates baseline, cross-event transfer
python scripts/robustness_region_blocked_cv.py    # unit-grouped versus region-blocked CV, both hurricanes
```

## 1. Bootstrap Intervals for Unit-Level Spearman rho

5,000 resamples of units.

| Event | Ranking | rho | 95% CI | p |
| --- | --- | ---: | --- | ---: |
| Milton (40 segments) | AlphaEarth + context + hazard | 0.77 | [0.55, 0.89] | < 0.001 |
| Milton | FEMA zone tier | -0.27 | [-0.57, 0.06] | 0.09 |
| Milton | Low elevation | -0.16 | [-0.45, 0.17] | 0.33 |
| Ian (166 blocks) | Hazard + AlphaEarth | 0.83 | [0.76, 0.88] | < 0.001 |
| Ian | AlphaEarth | 0.82 | [0.75, 0.87] | < 0.001 |
| Ian | FEMA SFHA share | 0.47 | [0.36, 0.57] | < 0.001 |

Paired difference, model minus FEMA: Milton [0.61, 1.36]; Ian [0.25, 0.46].

Reading: the model's advantage over the flood map is robust on both events. The
negative FEMA correlation on Milton is not distinguishable from zero with 40
segments, so the manuscript now says the map does not rank damage within the
town and treats the reversal as a tendency.

## 2. Coordinates Baseline and Region-Blocked CV

Random forest (500 trees, balanced). Unit-grouped: five folds grouped by street
segment (Milton) or 0.005-degree block (Ian). Region-blocked: five contiguous
k-means regions of projected coordinates, each predicted from the other four.

| Validation | Features | Milton macro-F1 | Milton segment rho | Ian macro-F1 | Ian block rho |
| --- | --- | ---: | ---: | ---: | ---: |
| Unit-grouped | Coordinates only | 0.515 +/- 0.085 | 0.80 | 0.522 +/- 0.038 | 0.78 |
| Unit-grouped | AlphaEarth | 0.590 +/- 0.075 | 0.75 | 0.534 +/- 0.024 | 0.82 |
| Region-blocked | Coordinates only | 0.348 +/- 0.056 | 0.29 | 0.258 +/- 0.023 | 0.41 |
| Region-blocked | AlphaEarth | 0.478 +/- 0.150 | 0.62 | 0.406 +/- 0.031 | 0.63 |

Reading: location alone reproduces most of the unit-level ranking under
unit-grouped CV, so those rankings partly reflect the spatial gradient of
damage. When whole regions are held out, coordinates lose their skill and the
embedding keeps rho of about 0.62, so the embedding carries signal beyond
location. Unit-grouped figures are upper estimates.

## 3. Cross-Event Transfer (AlphaEarth Only)

Train on all samples of one hurricane, predict the other with no target-event
label.

| Direction | Model | Macro-F1 | Unit rho | 95% CI |
| --- | --- | ---: | ---: | --- |
| Ian -> Milton | Logistic regression | 0.174 | 0.72 | [0.49, 0.85] |
| Ian -> Milton | Random forest | 0.312 | 0.70 | [0.47, 0.82] |
| Milton -> Ian | Logistic regression | 0.206 | 0.37 | [0.23, 0.50] |
| Milton -> Ian | Random forest | 0.181 | 0.65 | [0.54, 0.73] |

Reading: class assignments do not transfer (the predicted classes collapse
because the label distributions differ), but rankings transfer in part. A model
trained only on Ian ranks Milton's segments nearly as well as the within-event
model (0.75). The ordering of streets is the transferable output; class
thresholds need recalibration for each event.

## Caveats

- One seed.
- Ian's five regions are unbalanced (the largest holds 3,023 of 4,078 samples).
- Milton -> Ian transfer trains on a 1.4-km town and is sensitive to the classifier.

## Round 2 (2026-11-30, after external review): Stricter Checks

Command: `python scripts/robustness_strict_spatial.py`. This supersedes the
region-blocked rows above, which split 14 Horseshoe Beach segments and 2 Ian
blocks across regions and left test samples within 60 m of training samples.

Whole units are assigned to five contiguous regions (k-means on unit
centroids, no unit split); training samples within 60 m of any test sample are
dropped. Intervals are from a spatial block bootstrap over ten blocks of units.

| Case | Features | Macro-F1 | Unit rho | Block-bootstrap 95% CI | Within-region rho |
| --- | --- | ---: | ---: | --- | --- |
| Horseshoe Beach | Coordinates | 0.216 +/- 0.110 | 0.14 | [-0.48, 0.58] | -0.81 to 0.68 |
| Horseshoe Beach | AlphaEarth | 0.402 +/- 0.046 | 0.61 | [0.19, 0.84] | 0.13 to 0.90 |
| Ian | Coordinates | 0.235 +/- 0.040 | 0.46 | [0.18, 0.62] | -0.30 to 0.26 |
| Ian | AlphaEarth | 0.410 +/- 0.032 | 0.64 | [0.44, 0.78] | 0.37 to 0.82 |

AlphaEarth minus coordinates: Horseshoe Beach [-0.17, 1.18] (not separable
from zero); Ian [0.01, 0.47]. Model minus FEMA under the block bootstrap:
Horseshoe Beach [0.39, 1.39]; Ian [0.22, 0.56].

Cross-event diagnostics:

| Direction | Model | Macro-F1 | Best constant | Predicted Mild / Moderate / Severe | Prevalence-matched macro-F1 | Unit rho |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| Ian -> Horseshoe Beach | LR | 0.174 | 0.213 | 18 / 53 / 2,485 | 0.500 | 0.72 |
| Ian -> Horseshoe Beach | RF | 0.312 | 0.213 | 813 / 1,743 / 0 | 0.470 | 0.70 |
| Horseshoe Beach -> Ian | LR | 0.206 | 0.181 | 3,752 / 1 / 325 | 0.363 | 0.37 |
| Horseshoe Beach -> Ian | RF | 0.181 | 0.181 | 0 / 4,078 / 0 | 0.465 | 0.65 |

Class shares are similar (Horseshoe Beach 26/47/28%; Ian 34/37/29%), so label
prevalence does not explain the collapse of class assignments. The earlier
reading in Section 3 above ("because the label distributions differ") is
withdrawn; the causes are not separated.

## Known Data Problems Confirmed in Round 2

- **Horseshoe Beach capture dates.** The captures date from 2023-08-29 and
  2024-10-17 (Yang et al., 2025) and span Hurricanes Idalia, Helene, and
  Milton. The manuscript keeps the Milton case name for the post-event
  observation and discloses the dates. NOAA aerial imagery from 2023-08-31 and
  2024-10-02 covers the town (`scripts/noaa_aerial_mosaic.py`); the 2 October
  mosaic already shows extensive destruction before Milton.
- **Time boundary.** `hazard_features.py` aggregates every archived advisory,
  including products issued after Milton's landfall (the affected columns are
  constant across the town). The Ian archive also contains such advisories; see
  [lead_time_and_few_label_transfer.md](lead_time_and_few_label_transfer.md) for
  the analysis by lead time. Ian context features use NLCD 2023; the 2023
  AlphaEarth composite includes about four months after Idalia.
- **Stage B protocol.** Stage A predictions that drive generation are
  out-of-fold CV predictions, and 223 to 351 of the 384 test samples enter the
  training of the fold models; the "real image" value in Table 5 is the Table 3
  CV result, not the probe on the test split.
- **Fig. 3** is redrawn from one run by `scripts/make_fig3_same_run.py`
  (`paper/figures/manuscript_v8/`).
