# Annotation Reference Data

This directory stores non-image annotation files used by PrepStreet.

## Files

| File | Description |
| --- | --- |
| `llm_human_damage_annotations.xlsx` | Sample-level LLM and human annotations for the bi-temporal hurricane dataset. |

## Workbook Schema

`llm_human_damage_annotations.xlsx` contains one sheet with 2,556 rows.

| Column | Description |
| --- | --- |
| `root` | Sample directory id, matching the image-pair directory under the local dataset. |
| `summary_contrast-llm` | LLM-generated damage summaries and pre/post contrast text. |
| `human_damage_perception` | Human damage severity label. |
| `txt_content-human` | Human-written object and damage description text. |

`human_damage_perception` is the canonical severity target for this repository. Do not use the deprecated upstream `degree` field from `Location.csv` for experiments.

Original local source: desktop shortcut named `llm & human label.lnk`, resolving to `0311_POST_cleaned.xlsx`.
