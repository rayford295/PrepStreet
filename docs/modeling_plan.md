# Modeling Plan

PrepStreet is designed to separate historical training signals from future preparedness inference.

## Inputs

Training can use paired historical samples:

- pre-disaster street-view image
- pre-event hazard or hurricane forecast features
- observed post-disaster street-view image
- damage severity labels
- semantic damage scores and descriptions
- spatial features such as coordinates, street segment, boundary membership, or building inventory

Preparedness inference should use only pre-disaster and pre-event information:

- pre-disaster street-view image
- forecast track, wind radii, arrival time, surge or flood-relevant features
- auxiliary pre-event spatial features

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
2. Add train/validation/test split generation with spatial grouping to avoid leakage.
3. Implement image-only severity baselines.
4. Add hazard and spatial feature ingestion.
5. Add semantic prediction heads.
6. Add street-segment aggregation for risk maps.
7. Add generation experiments once supervised predictors and evaluation scripts are stable.

