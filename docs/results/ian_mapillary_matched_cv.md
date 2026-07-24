# Ian Mapillary Matched-Subset Grouped CV

Run date: 2026-07-24. This experiment upgrades the pilot fixed-split readout of
`ian_mapillary_subset_validation.py` (test n=47/50) to the Milton protocol:
**5-fold GroupKFold by `spatial_block_id`** over every Ian sample with a
pre-event Mapillary match, reporting per-fold macro-F1 mean +/- std and pooled
out-of-fold (OOF) metrics. A frozen post-disaster image probe
(`oracle_post_image_deep`, DINOv2 + LR/RF) runs on **the same folds**, so the
pre-event-vs-post-disaster comparison is apples-to-apples — mirroring the
Milton oracle design.

## Command

```powershell
python scripts\ian_mapillary_matched_cv.py
python scripts\ian_mapillary_coverage_bias.py
```

## Data And Splits

- `matched`: 886 samples (all with a selected pre-event Mapillary counterpart),
  128 spatial blocks. Label mix 512 mild / 288 Moderate / 86 Severe.
- `good`: 651 samples (<=50 m, heading delta <=60 deg), 113 blocks.
  387 mild / 191 Moderate / 73 Severe.
- All models are fit within the coverage subset only; nothing is transferred
  from the full-Ian fixed split.

## Severity Classification (headline rows)

`matched` subset (n=886), fold mean +/- std (OOF in parentheses):

| Feature set | Model | Macro-F1 | Share of oracle (fold mean) |
| --- | --- | --- | ---: |
| `oracle_post_image_deep` | LR | 0.6028 +/- 0.0593 (0.6239) | 100% |
| `hazard_alphaearth` | RF | 0.5616 +/- 0.0854 (0.6004) | 93.2% |
| `pre_mapillary_env_hazard_alphaearth` | LR | 0.5431 +/- 0.0510 (0.5573) | 90.1% |
| `alphaearth_overhead` | LR | 0.5388 +/- 0.0726 (0.5564) | 89.4% |
| `pre_mapillary_alphaearth` | RF | 0.5333 +/- 0.0968 (0.5562) | 88.5% |
| `pre_mapillary_image_deep` | RF | 0.5202 +/- 0.0948 (0.5459) | 86.3% |

`good` subset (n=651):

| Feature set | Model | Macro-F1 | Share of oracle (fold mean) |
| --- | --- | --- | ---: |
| `oracle_post_image_deep` | LR | 0.6791 +/- 0.0819 (0.6906) | 100% |
| `hazard_alphaearth` | RF | 0.6287 +/- 0.0548 (0.6423) | 92.6% |
| `pre_mapillary_env_hazard_alphaearth` | RF | 0.6170 +/- 0.0838 (0.6290) | 90.9% |
| `alphaearth_overhead` | RF | 0.6151 +/- 0.0635 (0.6252) | 90.6% |
| `pre_mapillary_image_deep` | RF | 0.6105 +/- 0.0757 (0.6191) | 89.9% |

## Coverage Bias (must be reported with any subset claim)

From `coverage_bias.md` — the Mapillary-covered subset is strongly skewed
toward lightly damaged areas:

| Scope | n | mild | Moderate | Severe | d(mild) | d(Sev) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 4,078 | 34.2% | 37.3% | 28.5% | +0.0 | +0.0 |
| matched | 886 | 57.8% | 32.5% | 9.7% | +23.6 | -18.8 |
| good | 651 | 59.4% | 29.3% | 11.2% | +25.3 | -17.3 |

## Interpretation

1. **The Milton headline replicates on Ian under the same protocol.** Pre-event
   feature stacks recover ~86-93% of the same-fold post-disaster oracle; the
   best pre-event stack (`hazard_alphaearth`) reaches 93.2% (matched) / 92.6%
   (good) of the oracle fold mean.
2. **Hazard features earn real weight on Ian, unlike Milton.** Ian spans 128+
   spatial blocks across southwest Florida, so forecast variables genuinely vary
   within the dataset; `hazard_alphaearth` is the strongest pre-event stack.
   This supports the scale-conditional reading of forecast products: a global
   condition within one small town, a discriminator across a multi-community
   extent.
3. **Pre-event ground imagery adds little beyond overhead+hazard on Ian.**
   `pre_mapillary_image_deep` is the weakest pre-event family here, and adding
   it to the stacks does not clearly beat `hazard_alphaearth`. Mapillary
   crowd-sourced imagery is heterogeneous in age/quality — a caveat, not a
   refutation of the Milton pre-image result (which used same-provider,
   one-year-old panoramas).
4. **The earlier pilot numbers (0.7079/0.7331 on n=50) should not be quoted.**
   They came from a 50-sample test split with 4 Severe examples; this CV
   readout supersedes them.
5. **Coverage bias is material.** The covered subset under-represents Severe by
   ~19 pp; subset claims describe Mapillary-covered areas, not the full Ian
   footprint. The full-set AlphaEarth external validation (0.5687 vs post-street
   0.6500, 87.5% recovery) remains the unbiased Ian headline.

## Output Files

```text
data/reference/external_validation/ian_pre_mapillary/matched_cv/
  {matched,good}_cv_fold_metrics.csv
  {matched,good}_cv_summary.csv
  {matched,good}_oof_predictions.csv
  coverage_bias.{csv,md}
  summary.md
  run_profile.json
```

Local ignored caches:

```text
outputs/features/ian_mapillary_pre_image_deep_embeddings.csv
outputs/features/ian_matched_post_image_deep_embeddings.csv
```
