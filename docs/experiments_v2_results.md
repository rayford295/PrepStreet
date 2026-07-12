# Experiments v2: Grouped Spatial CV, Deep Embeddings, and Semantic Multi-Labels

Run date: 2026-07-04. Local run directory: `outputs/experiments/v2_full` (outputs are
gitignored; this document records the committed summary).

## Protocol Changes vs. Initial Baselines

1. **Data-boundary fix.** All `best_track_eval_only_*` columns are now excluded from
   model inputs (`EXCLUDED_FEATURE_PREFIXES` in `experiments.py`). The initial
   baseline run had let three retrospective best-track columns into the hazard
   feature set; hazard results below are the corrected, forecast-time-only numbers.
2. **Grouped spatial cross-validation.** Single train/val/test splits are replaced by
   5-fold GroupKFold over `spatial_group_id` (street-segment groups). Metrics are
   reported as mean±std over folds plus pooled out-of-fold (OOF) scores, which
   removes the val/test distribution-shift instability observed in the initial run.
3. **Deep image features.** Frozen DINOv2 ViT-B/14 embeddings (CLS + patch-mean,
   1536-d) extracted at 224x448 for all 2,556 pre- and post-disaster panoramas.

## Severity Classification (5-fold grouped CV, canonical `human_damage_perception`)

| Feature set | Best model | macro-F1 (mean±std) | Balanced acc | OOF per-class F1 (mild/Mod/Sev) |
| --- | --- | --- | --- | --- |
| hazard_clean (forecast-time only) | RF | 0.3053±0.0522 | 0.3254 | 0.27 / 0.39 / 0.27 |
| image_handcrafted | RF | 0.5020±0.0899 | 0.5035 | 0.49 / 0.61 / 0.48 |
| retrieval baseline (3-NN, deep pre-embeddings) | - | 0.5626 (OOF) | 0.5516 | 0.53 / 0.62 / 0.54 |
| image_deep_pre (DINOv2) | RF | 0.5635±0.1207 | 0.5544 | 0.54 / 0.68 / 0.56 |
| image_deep_env | RF | 0.5682±0.1159 | 0.5591 | 0.54 / 0.68 / 0.57 |
| **image_deep_env_hazard** | RF | **0.5694±0.1098** | 0.5600 | 0.54 / 0.68 / 0.57 |
| oracle_post_image_deep (upper bound) | RF | 0.6457±0.0949 | 0.6343 | 0.48 / 0.74 / 0.79 |

Key findings:

- **Pre-disaster information recovers ~88% of the post-disaster oracle's macro-F1**
  (0.569 vs 0.646). This is the central quantitative evidence that ground-level
  damage severity is substantially anticipatable before impact.
- **Hazard-only collapses to near-chance (0.31) once retrospective columns are
  removed**, confirming that single-event forecast products act as a global storm
  condition, not a within-community discriminator. The earlier 0.43-0.47 hazard
  numbers were inflated by the best-track leak.
- Deep embeddings beat handcrafted image statistics by ~6 macro-F1 points; adding
  environmental/NSI features on top of deep image features gives a small further gain.
- The 3-NN retrieval baseline (0.563) nearly matches the best trained classifier -
  an important reference bar for the generative track.

## Damage Semantic Multi-Label (human-text reference, grouped CV, logistic probe)

| Category | Prevalence | OOF AUC | OOF AP | Verdict |
| --- | ---: | ---: | ---: | --- |
| fallen_trees | 0.19 | 0.604 | 0.269 | Most predictable |
| structural_damage | 0.38 | 0.556 | 0.449 | Weakly predictable |
| debris | 0.81 | 0.541 | 0.821 | Weak (high base rate) |
| power_infrastructure | 0.45 | 0.507 | 0.458 | Not predictable |
| flooding | 0.01 | 0.484 | 0.012 | Too rare to evaluate |
| road_blockage | 0.004 | 0.539 | 0.005 | Too rare to evaluate |
| accessibility_disruption | 0.001 | - | - | Too rare to evaluate |

This directly instantiates the proposal's expected capability boundary: vegetation
damage is the most anticipatable category, while flooding and access disruption
cannot be evaluated from this event's human descriptions alone.

**Labeling note.** LLM-generated descriptions mention damage vocabulary in >99% of
samples regardless of severity (they were prompted to describe damage), so keyword
weak-labeling saturates on LLM text. Human-written descriptions are the only
discriminative reference; `data/reference/semantic_labels/verification_sample.csv`
is the stratified subset queued for manual audit before paper-grade evaluation.

## Retrieval Baseline Detail

3-NN over frozen DINOv2 pre-disaster embeddings, grouped CV: severity macro-F1
0.5626, balanced accuracy 0.5516; semantic score MAE - trees 10.3, trash 10.8,
building 18.2, water 12.6. The retrieved neighbor's post-disaster image also serves
as a no-learning generation baseline in the generative evaluation harness.

## Street-Segment Decision Utility (RQ3)

Out-of-fold expected-severity scores from `image_deep_env_hazard/logistic_balanced`
aggregated over 40 street segments (>=5 samples each), compared with observed
mean severity per segment:

| Method | Spearman | Top-5 hit | Top-10 hit | Hotspot Jaccard (top 20%) |
| --- | ---: | ---: | ---: | ---: |
| **Model prediction** | **0.7701** | **0.60** | **0.70** | **0.60** |
| Naive low-elevation ranking | -0.1589 | 0.00 | 0.00 | 0.00 |
| Naive low-foundation-height ranking | 0.4649 | 0.20 | 0.50 | 0.3333 |

The model-derived risk map substantially outperforms both naive vulnerability
rankings; elevation alone is actively misleading for within-community inspection
prioritization in this event.

## Feature-Family Permutation Importance (RQ2)

Logistic probe on `image_deep_env_hazard` (baseline macro-F1 0.4955), permuting
each family jointly on held-out folds:

| Family | Columns | Macro-F1 drop |
| --- | ---: | ---: |
| image (DINOv2) | 1536 | 0.1544±0.0482 |
| elevation | 5 | 0.0005 |
| hazard | 43 | -0.0036 |
| landcover | 15 | -0.0046 |
| nsi_structures | 29 | -0.0088 |

Pre-disaster visual cues carry essentially all point-level signal; tabular context
is individually predictive (environmental_nsi alone reaches 0.546) but redundant
once deep image features are present.

## Semantic Score Regression (deep features, grouped CV)

Deep features turn all previously negative handcrafted R2 values positive:

| Target | Best model | OOF MAE | OOF R2 |
| --- | --- | ---: | ---: |
| building | RF (image_deep_pre) | 17.22 | 0.3048 |
| trash | RF (image_deep_pre) | 9.77 | 0.2904 |
| trees | RF (image_deep_pre) | 9.69 | 0.2878 |
| water | RF (image_deep_env) | 11.25 | 0.1337 |

Water remains the hardest target, consistent with the proposal's expectation that
flooding depends on microtopography not visible in street-level imagery.

## Leak-Fixed v1 Split-Protocol Rerun

With `best_track_eval_only_*` removed, the hazard-only baseline drops from test
macro-F1 0.4276 (initial run, leaked) to 0.3103 - confirming the initial hazard
numbers were inflated by retrospective best-track columns. Full CSVs in
`outputs/experiments/baseline_leakfix_full/` (local).

## Generation Experiment (InstructPix2Pix fine-tune)

Fine-tuned `timbrooks/instruct-pix2pix` on the 1,789 train-split pre->post pairs
(12k steps, 512x256, final loss 0.095; hurricane scenario encoded as a global
instruction prompt since Milton's forecast is spatially constant here). All 384
test-split scenarios generated from pre-disaster imagery only and scored against
observed post-disaster imagery. Baselines: `copy_pre` (no-change) and
`retrieval_post` (3-NN neighbor's real post image).

| Metric (test, n=384) | Generated | copy_pre | retrieval_post |
| --- | ---: | ---: | ---: |
| LPIPS vs real post (lower better) | **0.3694** | 0.4538 | 0.3925 |
| SSIM vs real post | **0.4669** | 0.3994 | 0.4420 |
| Severity consistency (probe macro-F1) | 0.3133 | 0.0967 | **0.5156** |
| Semantic F1: fallen_trees | **0.3238** | 0.2271 | 0.2044 |
| Semantic F1: debris | 0.8198 | 0.6872 | **0.8571** |
| Semantic F1: power_infrastructure | **0.5176** | 0.1582 | 0.4248 |
| Semantic F1: structural_damage | 0.3264 | 0.5844 | 0.3008 |

Reading:

- **The generative model produces the perceptually closest scenes to observed
  post-disaster reality** (best LPIPS and SSIM) while preserving place identity -
  the core scenario-visualization claim holds.
- **Severity calibration is the current weakness** (0.31 vs retrieval's 0.52).
  With a constant scenario prompt, generation severity is driven by visual
  vulnerability alone and regresses toward the average damage level. Retrieval
  wins severity consistency but swaps in a different location's image (lower
  SSIM), i.e., it sacrifices exactly the place-specific visualization that
  preparedness communication needs.
- The clear next step is **predict-then-generate**: condition the generator on
  the discriminative model's predicted severity/semantics (the proposal's
  semantic-conditioning channel), closing the calibration gap while keeping
  place fidelity.

## CNN Probe: ResNet-50 Trained on Real Post-Disaster Imagery (CAS-style)

ResNet-50 fine-tuned end-to-end on the 1,789 real post-disaster train-split
images (class-weighted CE, val-selected epoch, val macro-F1 0.734), then frozen
and applied to four image sets for the same 384 test samples and labels:

| Test images | Accuracy | Balanced acc | Macro-F1 | Per-class F1 (mild/Mod/Sev) |
| --- | ---: | ---: | ---: | --- |
| Real post-disaster (reference) | 0.6797 | 0.6816 | **0.6586** | 0.47 / 0.68 / 0.83 |
| Retrieval neighbor post | 0.5625 | 0.5322 | 0.5268 | 0.35 / 0.61 / 0.62 |
| **Generated scenarios** | 0.3229 | 0.3892 | **0.2894** | 0.31 / 0.40 / 0.16 |
| Copied pre-image (sanity floor) | 0.1693 | 0.3333 | 0.0965 | predicts all mild |

Diagnostics:

- The probe itself is sound: copied pre-images are classified `mild` almost
  unanimously (365/384), exactly what an undamaged scene should elicit.
- **The generator systematically under-expresses damage.** The generated-image
  confusion matrix shifts mass toward `mild`: 139/207 Moderate and 64/112 Severe
  samples are read as mild, and Severe F1 collapses to 0.16. This is a
  directional bias, not noise - with a constant scenario prompt the model
  regresses toward the mildest plausible rendering of each scene.
- Agreement between two independent probes (frozen DINOv2-linear: 0.31; fine-tuned
  ResNet-50: 0.29) makes the finding robust to probe choice.
- Together with the perceptual result (generated images are the closest to real
  post scenes on LPIPS/SSIM), the evidence localizes the failure mode precisely:
  scene realism is achieved, **severity dosage is not** - the strongest possible
  motivation for severity-conditioned (predict-then-generate) training.

## Surge Inundation Point Sampling (forecast-time)

NHC per-advisory Potential Storm Surge Flooding GeoTIFFs (10% exceedance) were
point-sampled at all 2,556 locations. Coverage finding: the final advisory's
raster window shifted toward Tampa Bay and **excludes Horseshoe Beach**, but the
pre-landfall advisories 05-15 - the products actually available during
preparedness lead time - fully cover the study area. Sampled values use the NHC
category coding (VAT 1-5); Horseshoe Beach peaks at category 1 ("up to 1 ft") on
54-85 of 2,556 points depending on advisory - the first forecast variable with
any within-community spatial variation.

Grouped-CV effect of adding surge features (RF, macro-F1 mean over folds):

| Feature set | Without surge | With surge |
| --- | ---: | ---: |
| hazard (forecast-time) | 0.3053 | 0.3186 |
| environmental_nsi | 0.5458 | 0.5522 |
| image_deep_env_hazard | 0.5694 | 0.5609 |
| surge only | - | 0.1842 |

**Honest negative result:** even the only spatially-varying forecast product adds
marginal-to-no discriminative signal here, because the 10%-exceedance forecast
placed nearly the whole town in a single inundation class (97% of points
identical). This is the strongest available counter-test of - and further
support for - the paper's claim that hurricane forecast products act as global
storm conditions rather than street-level discriminators at small-community
scale.

## Severity-Conditioned Generation (predict-then-generate)

Retrained the generator with per-sample severity prompts (canonical
`human_damage_perception` labels, train split only; 12k steps, final loss 0.095).
Test-split generation under three prompt policies, DINOv2-probe severity
consistency vs the same probes as before:

| Generation policy | Severity macro-F1 | SSIM | LPIPS |
| --- | ---: | ---: | ---: |
| Unconditioned (constant prompt) | 0.3133 | 0.4669 | 0.3694 |
| **Predicted severity (deployable, OOF predictions)** | **0.3658** | 0.4629 | 0.3925 |
| Ground-truth severity (conditioning ceiling) | 0.4830 | 0.4613 | 0.3920 |
| Retrieval-post reference | 0.5156 | 0.4420 | 0.3925 |

- **The conditioning channel works**: oracle severity prompts lift consistency
  from 0.31 to 0.48 (+54% relative) at essentially no cost in place fidelity,
  nearly closing the gap to retrieval while keeping the highest SSIM.
- The deployable predict-then-generate pipeline lands at 0.37; the remaining
  gap to 0.48 is exactly the imperfection of the severity predictor (0.57
  macro-F1) - so classifier improvements transfer directly to generation quality.

## Scenario Controllability (Cat 1 vs Cat 5)

Same 99 stratified test streets generated under four hypothetical prompts;
probe-read severity distribution per condition:

| Prompt condition | mild / Moderate / Severe | Mean severity (0-2) |
| --- | --- | ---: |
| severity: mild | 99 / 0 / 0 | 0.000 |
| Category 1 wording | 60 / 35 / 4 | 0.434 |
| Category 5 wording | 46 / 42 / 11 | 0.646 |
| severity: severe | 1 / 13 / 85 | 1.848 |

- **The severity dial is near-fully controllable**: the same streets render as
  uniformly mild (99/99) or overwhelmingly severe (85/99) on demand - the core
  interaction the WebGIS preparedness tool needs.
- Category-1 vs Category-5 wording (never seen in training) still produces a
  monotone response (0.43 -> 0.65), showing the prompt space generalizes beyond
  the trained severity tokens, though with much smaller dynamic range.

## Status

All planned experiments for the single-event setting are complete:
discriminative baselines (grouped CV, deep embeddings, oracle bound), retrieval
baseline, semantic multi-labels, feature importance, street-segment decision
utility, surge point sampling, unconditioned and severity-conditioned
generation, CAS-style CNN probing, and scenario controllability. Remaining
paper-track items: manual audit of `verification_sample.csv` (deferred by
decision), qualitative figure selection, and a second community/event for
generalization (deferred by decision).

## Reproduction

```powershell
prepstreet build-semantic-labels
prepstreet run-experiments-v2 --data-root "<Bi-temporal_hurricane>"
prepstreet run-retrieval-baseline
prepstreet train-generation --data-root "<Bi-temporal_hurricane>"
prepstreet generate-scenarios --data-root "<...>" --unet-dir outputs/generation/ip2p_milton/unet_final
prepstreet evaluate-generation --data-root "<...>" --generated-dir outputs/generation/ip2p_milton/generated_test
```

## Overhead Embedding Extension: LGND-served AlphaEarth (AEF 2022)

Run date: 2026-07-11. Run directory: `outputs/experiments/v2_lgnd` (same
protocol, seed, and folds as v2; numbers are directly comparable). Feature
source: 64-d quantized AlphaEarth Foundations vectors served by the LGND API
as 320 m mean chips (`CONUS AEF 2022`, calendar-year 2022, verified fully
pre-Milton). All 2,556 samples map into **12 chips** across the study area;
extraction provenance in `metadata/lgnd_aef_profile.json`.

| Feature set | Best model | macro-F1 (mean±std) | vs reference |
| --- | --- | --- | --- |
| lgnd_aef_overhead (no street view) | LR | **0.4779±0.1181** | hazard_clean 0.3053; image_handcrafted 0.5020 |
| image_deep_lgnd_aef | RF | 0.5538±0.1041 | image_deep_pre 0.5635 |
| image_deep_env_hazard_lgnd_aef | RF | 0.5612±0.0967 | image_deep_env_hazard 0.5694 |

Findings:

1. **The overhead-context hypothesis is confirmed at coarse granularity.**
   Twelve 320 m AEF chips alone reach 0.478 macro-F1 on held-out street
   segments - far above forecast-scale hazard features (0.31) and close to
   handcrafted street-image statistics (0.50). Pre-event overhead annual
   embeddings carry real within-community damage-severity signal.
2. **No incremental value on top of street view at this granularity.**
   Every combination including the 12-chip features scores slightly below
   its non-AEF counterpart (-0.8 to -1.0 macro-F1 points, within fold std).
   At 320 m the overhead signal is redundant with what DINOv2 already
   encodes from the ground - and twelve unique vectors over 2,556 samples
   behave partly as a coarse location code.
3. **What this motivates, precisely:** the open question is now whether
   *fine-grained* overhead context (GEE AlphaEarth at 10 m, per-point,
   year 2023) adds non-redundant signal - 32x finer than these chips. The
   negative combo result here is about chip granularity, not about
   AlphaEarth: the standalone 0.478 says the embedding space itself is
   informative.


### AEF across all three experiment tracks (run `v2_lgnd2022_full`, 2026-07-12)

With AEF wired into the full suite (same protocol/seed), the overhead
embedding's role differentiates sharply by target granularity:

**Severity classification** — as recorded above: standalone signal (0.478),
subsumed by street view in combination.

**Damage-semantic categories (human-text reference, OOF AUC, aef_overhead
vs. image_deep_pre):** fallen_trees **0.610 vs. 0.604**, structural_damage
**0.605 vs. 0.556**, debris **0.587 vs. 0.541**, power_infrastructure
**0.552 vs. 0.507**. Twelve 320 m chips **match or exceed the street-view
probe on every evaluable category** - and combining the two does not help
(image_deep_aef falls between or below). Category-level damage semantics are
substantially a neighborhood-scale phenomenon.

**Continuous semantic scores (OOF R2, aef_overhead):** building 0.01,
trash/trees/water negative - the overhead embedding alone carries
**no continuous fine-grained signal**; image_deep_aef tracks image_deep_pre
(0.24/0.20/0.21/0.06), again with no gain.

**Feature-family importance (full stack + AEF):** permuting the 64 AEF
dimensions drops macro-F1 by 0.019 ± 0.036 - the only non-image family with
a positive point estimate (env/hazard families sit at ~0), though within
noise.

**Reading:** the coarser the target, the more the overhead view suffices.
Neighborhood-scale context (severity tendency, which damage *categories*
occur) is readable from 320 m annual embeddings; per-address continuous
severity requires the ground-level witness. This gives the paper a
scale-of-information account rather than a bare redundancy claim.


### Generation with overhead-only predictions (run `eval_test_aefpred`, 2026-07-12)

New error-ladder rung: the deployable predict-then-generate pipeline
re-run with prompts selected by the **overhead-only AEF predictor**
(lgnd_aef_overhead/logistic_balanced, 0.478 macro-F1) instead of the
street-view stack (0.569).

| Conditioning source | Severity macro-F1 | SSIM | LPIPS |
| --- | ---: | ---: | ---: |
| Unconditioned (v2 record) | 0.313 | - | - |
| **AEF-only predicted (new)** | **0.3703** | 0.4546 | 0.3937 |
| Street-view predicted (v2 record) | 0.366 | - | - |
| GT-conditioned (v2 record) | 0.483 | 0.4613 | 0.3920 |

Findings: (1) the predicted rung is **insensitive to predictor provenance**
in the 0.48-0.57 macro-F1 range - the three-token conditioning channel,
not predictor quality, binds; (2) deployment implication: scenario
calibration survives with *no street-view predictor at all* - satellite
embeddings pick the severity dial, one pre-event photo is the canvas.
Single-run numbers, no CI; both rungs are single evaluations under the
same protocol and seed.


## Fine-Grained Overhead Embeddings: GEE AlphaEarth 2023 at 10 m (run `v2_alphaearth2023`)

Run date: 2026-07-12. Feature source: per-10 m GEE AlphaEarth annual
embeddings, year 2023 (time-aligned with pre-event street imagery), 64 point
values + 64 30-m neighborhood means, float precision, **908 unique point
embeddings** across the 2,556 samples (vs. 12 chips at 320 m). Provenance:
`metadata/alphaearth_profile.json`. Same protocol/seed/folds as v2.

### Severity classification - the redundancy verdict reverses at 10 m

| Feature set | Best model | macro-F1 (mean±std) |
| --- | --- | --- |
| **image_deep_env_hazard_alphaearth (new best)** | RF | **0.5987±0.1103** |
| **alphaearth_overhead (10 m, no street view)** | RF | **0.5972±0.0733** |
| image_deep_alphaearth | RF | 0.5884±0.1148 |
| image_deep_env_hazard (prior best) | RF | 0.5694±0.1098 |
| image_deep_pre | RF | 0.5635±0.1207 |
| lgnd_aef_overhead (320 m, 2022) | LR | 0.4779±0.1181 |

1. **The 10 m overhead embedding alone beats the street view** (0.5972 vs.
   0.5635) and even the prior full pre-event stack (0.5694), with the
   smallest fold variance of any feature set (±0.073).
2. **Granularity decides everything.** At 320 m the overhead signal is
   subsumed by the street view; at 10 m it *leads*. The prior "street view
   subsumes overhead context" conclusion is now explicitly
   granularity-conditional.
3. Full stack + AlphaEarth reaches **0.5987** - pre-event information now
   recovers **93% of the post-disaster oracle** (0.5987/0.6457), up from 88%.

### Damage-semantic categories (human reference, OOF AUC)

| Category | image_deep_pre | 320 m AEF | 10 m AlphaEarth |
| --- | ---: | ---: | ---: |
| fallen_trees | 0.604 | 0.610 | **0.623** |
| structural_damage | 0.556 | 0.605 | **0.613** |
| debris | 0.541 | **0.587** | 0.571 |
| power_infrastructure | 0.506 | **0.552** | 0.489 |

Overhead leads on vegetation and structural categories; the street view's
one systematic advantage domain, power infrastructure, is exactly the
category whose evidence (poles, lines) is visible from the ground and not
from above - supporting a view-specific-competence reading rather than a
single dominant view.

*(Regression, family importance, and segment-utility numbers to be appended
when the running suite completes.)*


### 10 m AlphaEarth: remaining tracks (suite completed 2026-07-12)

**Continuous semantic scores also reverse.** Unlike the 320 m chips
(R2 ~ 0), the 10 m overhead embedding alone reaches OOF R2 0.213 / 0.168 /
0.160 / 0.037 (building/trash/trees/water) - roughly 80% of the street-view
probe's R2 from zero street-view input. image_deep_alphaearth (0.261/0.237/
0.233/0.065) edges image_deep_env on trash and trees.

**Family importance (full stack + both AEF granularities):** permuting the
128 alphaearth_10m dimensions drops macro-F1 by **0.046 ± 0.025** - by far
the largest non-image family (320 m: 0.012; env/hazard families: ~0);
image remains first at 0.130.

**Street-segment decision utility (RQ3a):** replacing the prior full-stack
predictor with the AlphaEarth stack improves the deployable ranking -
Spearman rho **0.792** (from 0.770), top-10 hit rate **0.8** (from 0.7),
hotspot Jaccard 0.60 (unchanged). The overhead-only predictor alone ranks
at rho 0.739 / top-10 0.7 - matching the prior full stack with zero
street-view input. Naive elevation stays at -0.16.

The 2023/10 m story is now complete across all discriminative tracks:
classification, category semantics, continuous semantics, attribution, and
the segment-level decision product all improve or reverse in AlphaEarth's
favor at fine granularity, while the 320 m/2022 rows are retained
throughout as the granularity control.


### Generation ladder with the 10 m AlphaEarth predictor (run `eval_test_ae2023pred`)

| Conditioning source (predictor macro-F1) | Severity macro-F1 | SSIM | LPIPS |
| --- | ---: | ---: | ---: |
| Unconditioned | 0.313 | - | - |
| 320 m AEF predicted (0.478) | 0.370 | 0.455 | 0.394 |
| Street-view stack predicted (0.569) | 0.366 | - | - |
| **10 m AlphaEarth predicted (0.597)** | **0.3961** | **0.4617** | **0.3909** |
| GT-conditioned | 0.483 | 0.4613 | 0.3920 |

The 0.48-0.57 predictor plateau at ~0.37 breaks at 0.597: transfer resumes
at roughly one-for-one (+2.9 classifier points -> +3.0 generation points),
and place fidelity matches the GT-conditioned run. The strongest severity
dial for the visualization layer is now the predictor that needs no street
view at all. Single-run numbers, same protocol/seed across rungs.

