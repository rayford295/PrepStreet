"""Label consistency checks for PrepStreet metadata and annotations."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


LABEL_ORDER = ("mild", "Moderate", "Severe")
NORMALIZED_LABELS = {
    "mild": "mild",
    "moderate": "Moderate",
    "severe": "Severe",
}


def build_label_audit(
    locations_csv: str | Path = "data/reference/bi_temporal_hurricane/Location.csv",
    annotations_xlsx: str | Path | None = "data/reference/annotations/llm_human_damage_annotations.xlsx",
    output_dir: str | Path = "data/reference/label_audit",
    metadata_out: str | Path | None = "metadata/label_audit_profile.json",
) -> dict:
    """Write canonical-label distribution and annotation consistency reports."""

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    locations = pd.read_csv(locations_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    locations = locations.copy()
    locations["sample_id"] = locations["root"].map(sample_id_from_root)
    locations["human_damage_perception_normalized"] = locations["human_damage_perception"].map(normalize_label)

    distribution_path = out_root / "human_damage_label_distribution.csv"
    distribution_frame = pd.DataFrame(
        [
            {
                "label": label,
                "count": int(locations["human_damage_perception_normalized"].eq(label).sum()),
            }
            for label in LABEL_ORDER
        ]
    )
    distribution_frame.to_csv(distribution_path, index=False)

    annotation_payload = audit_annotations(locations, annotations_xlsx, out_root) if annotations_xlsx else {}

    payload = {
        "locations_csv": str(locations_csv),
        "annotations_xlsx": str(annotations_xlsx) if annotations_xlsx else "",
        "sample_count": int(len(locations)),
        "human_damage_perception_distribution": distribution(locations["human_damage_perception_normalized"]),
        "canonical_severity_target": "human_damage_perception",
        "files": {
            "label_distribution": distribution_path.as_posix(),
        },
        "recommendation": "Use human_damage_perception as the canonical severity target.",
    }
    if annotation_payload:
        payload["annotation_workbook_audit"] = annotation_payload
        payload["files"].update(annotation_payload.get("files", {}))

    if metadata_out:
        path = Path(metadata_out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_root / "label_audit_profile.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def audit_annotations(locations: pd.DataFrame, annotations_xlsx: str | Path, output_dir: Path) -> dict:
    """Compare the annotation workbook's human label to Location.csv."""

    annotations_path = Path(annotations_xlsx)
    if not annotations_path.exists():
        return {
            "status": "missing",
            "path": str(annotations_path),
            "matched_rows": 0,
            "human_label_conflict_count": "",
        }

    annotations = pd.read_excel(annotations_path, dtype=str, keep_default_na=False)
    annotations = annotations.copy()
    annotations["sample_id"] = annotations["root"].map(sample_id_from_root)
    human_column = "human_damage_perception"
    annotations["annotation_human_damage_perception_normalized"] = annotations[human_column].map(normalize_label)

    merged = locations[
        [
            "sample_id",
            "root",
            "human_damage_perception",
            "human_damage_perception_normalized",
            "score",
        ]
    ].merge(
        annotations[
            [
                "sample_id",
                "root",
                human_column,
                "annotation_human_damage_perception_normalized",
            ]
        ].rename(
            columns={
                "root": "annotation_root",
                human_column: "annotation_human_damage_perception",
            }
        ),
        on="sample_id",
        how="outer",
        indicator=True,
    )
    merged["location_annotation_human_conflict"] = (
        merged["human_damage_perception_normalized"].fillna("").ne("")
        & merged["annotation_human_damage_perception_normalized"].fillna("").ne("")
        & merged["human_damage_perception_normalized"].ne(merged["annotation_human_damage_perception_normalized"])
    )

    compare_path = output_dir / "annotation_workbook_join_audit.csv"
    merged.to_csv(compare_path, index=False)

    return {
        "status": "ok",
        "path": str(annotations_path),
        "annotation_rows": int(len(annotations)),
        "matched_rows": int(merged["_merge"].eq("both").sum()),
        "location_only_rows": int(merged["_merge"].eq("left_only").sum()),
        "annotation_only_rows": int(merged["_merge"].eq("right_only").sum()),
        "human_label_conflict_count": int(merged["location_annotation_human_conflict"].sum()),
        "files": {"annotation_join_audit": compare_path.as_posix()},
    }


def sample_id_from_root(value: str) -> str:
    text = str(value).strip()
    if not text:
        return ""
    return Path(text.replace("\\", "/")).name


def normalize_label(value: str) -> str:
    return NORMALIZED_LABELS.get(str(value).strip().lower(), "")


def distribution(series: pd.Series) -> dict[str, int]:
    counts = series.value_counts(dropna=False).to_dict()
    return {label: int(counts.get(label, 0)) for label in LABEL_ORDER}
