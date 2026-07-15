# Ian Pre-Event Mapillary Retrieval

This run searches pre-Hurricane Ian Mapillary imagery for each CVIAN post-disaster street-view sample. The goal is to create an Ian counterpart to the Milton pre/post street-view setup so that the project can test `image_deep_pre`, `image_deep_alphaearth`, and fuller Ian stacks.

## Search Protocol

| Field | Value |
| --- | --- |
| Dataset | CVIAN / Hurricane Ian |
| Samples | 4,078 post-SVI samples |
| Pre-event cutoff | 2022-09-28T00:00:00Z |
| Earliest imagery date | 2010-01-01T00:00:00Z |
| Search radius | 50 m |
| Candidate limit | 50 images per sample |
| Selection score | distance + 0.25 * heading_delta + 0.02 * age_days |
| Quality rule | good if <=50 m and heading delta <=60 deg; usable if <=100 m |

The Mapillary access token is supplied through `MAPILLARY_ACCESS_TOKEN` or `MLY_ACCESS_TOKEN`; it is not written to code or output files.

## Results

| Metric | Value |
| --- | ---: |
| Samples searched | 4,078 |
| Matched best pre-event images | 886 |
| Match rate | 21.73% |
| Good matches | 651 |
| Usable matches | 235 |
| Missing pre-event images | 3,192 |
| Candidate images scored | 12,953 |
| Median matched distance | 4.973 m |
| Median matched heading delta | 1.725 deg |
| Downloaded best-match images | 886 |

The matched subset is geographically and visually precise enough for an Ian pre-disaster street-view branch, but coverage is incomplete. The cleanest downstream design is therefore to report both the full post-SVI baseline and a matched-subset comparison where post-SVI, pre-Mapillary, AlphaEarth, and full-stack models use the same 886 samples.

## Artifacts

| Artifact | Path | Notes |
| --- | --- | --- |
| Script | `scripts/ian_mapillary_pre_event.py` | Searches, scores, resumes, and downloads Mapillary imagery. |
| Best-match index | `data/reference/external_validation/ian_pre_mapillary/best_matches.csv` | One row per Ian sample; includes match geometry and local image path when available. |
| Profile | `data/reference/external_validation/ian_pre_mapillary/profile.json` | Machine-readable run summary. |
| Summary | `data/reference/external_validation/ian_pre_mapillary/summary.md` | Human-readable run summary. |
| Candidate audit table | `data/reference/external_validation/ian_pre_mapillary/candidates.csv` | Local large audit file with all scored candidates. |
| Downloaded images | `data/external/ian_mapillary_pre/images/` | Local ignored image cache. |

## Next Step

Extract image embeddings for the 886 downloaded pre-event images, join them back to the Ian split files by `sample_id`, and evaluate:

| Experiment | Sample Scope |
| --- | --- |
| post-disaster street-only baseline | Full Ian set and matched subset |
| pre-Mapillary street-only | Matched subset |
| AlphaEarth-only | Full Ian set and matched subset |
| pre-street + AlphaEarth | Matched subset |
| pre-street + AlphaEarth + hazard/env | Matched subset |
