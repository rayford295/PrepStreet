# Modeling Plan

PrepStreet is designed to separate historical training signals from future preparedness inference.

## Inputs

Training can use paired historical samples:

- pre-disaster street-view image
- pre-event hazard or hurricane forecast features
- observed post-disaster street-view image
- canonical damage severity label: `human_damage_perception`
- semantic damage scores and descriptions
- spatial features such as coordinates, street segment, boundary membership, or building inventory

Preparedness inference should use only pre-disaster and pre-event information:

- pre-disaster street-view image
- forecast track, wind radii, wind-speed probabilities, arrival time, surge or flood-relevant features
- auxiliary pre-event spatial features such as roads, buildings, water proximity, and tract-level socioeconomic context

For the current single-event Horseshoe Beach case, advisory-scale hurricane features should be treated mainly as global storm-condition signals. They have little point-to-point variation across the approximately 1.5 km study area, so street-view imagery plus environmental and NSI structure features should carry most within-community discrimination.

Baseline results are logged in [results/README.md](results/README.md).

## Baselines

1. Severity classifier using pre-disaster imagery only.
2. Severity classifier using forecast/spatial features only.
3. Multimodal classifier using imagery plus forecast/spatial features.
4. Semantic score regression for `trees`, `trash`, `building`, and `water`.
5. Retrieval baseline that finds historically similar pre-disaster scenes and forecast contexts.

## Generative Direction

The generation module should be evaluated beyond visual realism. Recommended metrics include:

- severity consistency
- semantic damage consistency
- pre/post structural alignment
- street-segment hotspot overlap
- top-k high-risk segment retrieval
- inspection-priority ranking consistency

## Near-Term Implementation Steps

1. Build a clean manifest with paths, labels, semantic scores, coordinates, and text fields.
2. Add train/validation/test split generation with spatial grouping to avoid leakage. Done in `data/reference/spatial_context/spatial_splits.csv`.
3. Add hazard and spatial feature ingestion. Data is staged under `data/reference/nhc/AL142024/` and `data/reference/spatial_context/`.
4. Add street-segment aggregation for risk maps. Initial table is `data/reference/spatial_context/street_segment_risk.csv`.
5. Implement image-only severity baselines.
6. Add multimodal hazard/spatial severity baselines.
7. Add semantic prediction heads.
8. Add generation experiments once supervised predictors and evaluation scripts are stable.

## Label Policy

Use `human_damage_perception` for all severity-classification targets and reporting. The incorrect upstream severity field has been removed from committed metadata, derived feature tables, and generated manifests.
