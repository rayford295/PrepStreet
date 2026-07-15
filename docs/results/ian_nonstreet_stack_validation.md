# Ian Non-Street Stack Validation

Run date: 2026-07-15. This experiment extends the CVIAN / Hurricane Ian
external validation beyond AlphaEarth-only, while intentionally deferring
pre-disaster street-view features.

## Protocol

- Split: repaired CVIAN spatial-block split.
- Fit: `train` (n=3,253).
- Development check: `val` (n=410).
- Held-out report: `test` (n=415).
- Labels: `0_MinorDamage`, `1_ModerateDamage`, `2_SevereDamage` mapped to
  PrepStreet's `mild`, `Moderate`, `Severe`.
- Leakage guard: retrospective `best_track_eval_only_*` hazard columns are
  excluded by `tabular_features()`.

## Data Added

| Source | Rows | Notes |
| --- | ---: | --- |
| Ian AlphaEarth 2021 | 4,078 | 64 point + 64 30 m neighborhood features |
| NHC Ian 2022 hazard features | 4,078 | Forecast tracks, cone, radii, WSP, TOA/surge availability |
| Environmental / NSI / elevation / NLCD | 4,078 | NSI nearest and 50 m summaries, USGS elevation, NLCD 2023 |

The NSI source cache is large (about 279 MB) and remains local; the derived
sample-level feature table is the committed artifact.

## Main Test Result: Prespecified Logistic Probe

This table keeps the same model family used for the existing Ian AlphaEarth
external-validation row, so deltas are apples-to-apples.

| Feature set | Test macro-F1 | Balanced acc | Accuracy | Reading |
| --- | ---: | ---: | ---: | --- |
| `hazard_alphaearth` | **0.5840** | **0.5883** | **0.5831** | Best non-street stack |
| `alphaearth_overhead` | 0.5687 | 0.5739 | 0.5663 | AlphaEarth-only baseline |
| `environmental_alphaearth` | 0.5246 | 0.5438 | 0.5277 | Environmental features hurt here |
| `env_hazard_alphaearth` | 0.5244 | 0.5382 | 0.5277 | Full non-street stack is noisier |
| `env_hazard` | 0.4473 | 0.4625 | 0.4458 | Traditional tabular stack |
| `environmental_nsi` | 0.4038 | 0.4464 | 0.4217 | Weak alone |
| `hazard_clean` | 0.3389 | 0.3885 | 0.3663 | Above chance but weak |

Existing repaired-spatial post-disaster image baselines:

| Input mode | Macro-F1 |
| --- | ---: |
| post-disaster `street_only` | 0.6500 +/- 0.0131 |
| post-disaster `remote_only` | 0.5825 +/- 0.0079 |
| post-disaster `concat` | 0.6599 +/- 0.0219 |
| post-disaster `crossview` | 0.6416 +/- 0.0401 |

Key comparison:

| Ian setting | Macro-F1 | Recovery vs post-street | Gap vs post-street |
| --- | ---: | ---: | ---: |
| AlphaEarth 2021 only | 0.5687 | 87.5% | -0.0812 |
| **Hazard + AlphaEarth** | **0.5840** | **89.8%** | **-0.0660** |
| Post-disaster street-only baseline | 0.6500 | 100.0% | 0.0000 |

## Interpretation

1. **Hazard adds a small but real Ian gain on top of AlphaEarth.** The
   prespecified logistic probe improves from 0.5687 to 0.5840 macro-F1
   (+0.0153), essentially tying the post-disaster remote-only image baseline
   (0.5825).
2. **Environmental / NSI features do not transfer cleanly here.** They are
   weak alone and reduce the AlphaEarth stack in this fixed split. This may be
   true noise, a scale mismatch, or a sign that the Ian label geometry is
   dominated by storm exposure and overhead context rather than static building
   inventory.
3. **Pre-street remains the missing deployable view.** Once pre-disaster SVI is
   wired in, the relevant Ian table should add `image_deep_pre`,
   `image_deep_alphaearth`, and `image_deep_env_hazard_alphaearth` with the same
   split.

## Audit Output

The script also reports LR/RF val-selected metrics. In this spatial split, RF
often wins on `val` but underperforms the prespecified logistic probe on `test`,
matching the earlier AlphaEarth-only overfitting pattern. Therefore the table
above should be treated as the cleaner external-validation readout.

Output directory:

```text
data/reference/external_validation/ian_full_stack/nonstreet_stack/
```

Reproduction:

```powershell
python scripts\ian_nonstreet_stack_validation.py
```
