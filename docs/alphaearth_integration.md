# AlphaEarth Foundations integration

## Why this input

The v2 experiments exposed a structural gap: once retrospective best-track
columns were removed, hazard features collapsed to near-chance macro-F1
(0.31) because advisory-scale products have essentially no point-to-point
variation across the ~1.5 km Horseshoe Beach study area. All within-community
discrimination currently comes from ground-level DINOv2 embeddings, with
environmental/NSI features adding only a small increment (0.5635 → 0.5694).

[AlphaEarth Foundations](https://deepmind.google/blog/alphaearth-foundations-helps-map-our-planet-in-unprecedented-detail/)
(DeepMind, Google Earth Engine dataset `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`)
provides exactly the missing input class: a **64-dimensional learned
embedding per 10 × 10 m cell, annually**, integrating optical, radar, LiDAR,
and climate sources. Every one of the 2,556 samples gets its own overhead
context vector — a within-community discriminator from the overhead view,
independent of the street-level pipeline.

This also connects PrepStreet to the cross-view research line: DINOv2 is the
ground witness, AlphaEarth is the overhead witness, and their comparison and
combination is a cross-view experiment at feature level.

## Leakage rule (mandatory)

Hurricane Milton made landfall 2024-10-09. The **annual 2024 embedding
integrates post-storm scenes and is therefore leaked** with respect to
pre-event prediction. The extractor enforces:

- default `year=2023` (fully pre-event);
- `year >= 2024` raises unless `--allow-event-year` is passed, which exists
  only for an explicitly labeled leakage probe (measuring how much the 2024
  embedding "knows" about the damage is itself informative — but it must
  never appear in a pre-event feature set).

## Extraction

One-time Earth Engine setup (interactive):

```powershell
pip install earthengine-api
earthengine authenticate
```

Then:

```powershell
prepstreet alphaearth-prepare `
  --locations-csv data/reference/bi_temporal_hurricane/Location.csv `
  --out data/reference/spatial_context/sample_alphaearth_embeddings.csv `
  --year 2023 `
  --ee-project <your-gee-project-id> `
  --metadata-out metadata/alphaearth_profile.json
```

Output: one row per `sample_id` with 64 point-value columns
(`ae2023_e00..e63`, 10 m scale) and 64 neighborhood-mean columns
(`ae2023_nbhd30m_e00..e63`), plus a provenance profile (dataset id, year,
guard status, missing counts, extraction UTC).

## Experiment design (v2 protocol, unchanged elsewhere)

`run-experiments-v2` automatically adds three feature sets when the CSV
exists (skips them otherwise):

| Feature set | Question it answers |
| --- | --- |
| `alphaearth_overhead` | How much severity is predictable from the overhead annual embedding alone — no street view at all? |
| `image_deep_alphaearth` | Does overhead context add discrimination beyond the ground-level DINOv2 witness? |
| `image_deep_env_hazard_alphaearth` | Full-stack: does AlphaEarth subsume or complement the handcrafted env/NSI features? |

Same 5-fold GroupKFold over `spatial_group_id`, same models, same seed —
results are directly comparable to the committed v2 table.

**Reference bars (v2, macro-F1):** hazard_clean 0.3053 · environmental_nsi
(see v2 doc) · image_deep_pre 0.5635 · image_deep_env_hazard 0.5694 · oracle
post 0.6457.

**Reading the outcome:**

- `alphaearth_overhead` ≫ hazard_clean → overhead context is a real
  within-community signal (expected);
- `image_deep_alphaearth` > image_deep_env_hazard → AlphaEarth adds
  information the street view and handcrafted env features don't have;
- if `image_deep_alphaearth` ≈ image_deep_pre, the overhead embedding is
  redundant with the ground view at this site — also worth reporting.

Family-importance decomposition should list `ae` as its own family so the
gain is attributable.

## Status

- [x] Extractor, leakage guard, CLI command, v2 wiring, unit tests
- [ ] Earth Engine authentication (interactive; requires user)
- [ ] Run extraction (2,556 samples ≈ 7 chunks, minutes)
- [ ] Run v2 suite with the three new feature sets
- [ ] Record results in `docs/experiments_v2_results.md` (new section) and
      update the manuscript if the deltas are material
