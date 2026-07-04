"""Shared dataset schema constants."""

PAIR_FOLDERS = ("folder_0", "folder_1", "folder_2")

FOLDER_LABELS = {
    "folder_0": "mild",
    "folder_1": "Moderate",
    "folder_2": "Severe",
}

CANONICAL_SEVERITY_TARGET = "human_damage_perception"
CANONICAL_SEVERITY_TARGET_DERIVED = "target_human_damage_perception"
DEPRECATED_DEGREE_COLUMN = "degree_deprecated_source_label"

METADATA_COLUMNS = (
    "degree",
    "score",
    "trees",
    "trash",
    "building",
    "water",
    "image_path",
    "year",
    "root",
    "summary",
    "contrast",
    "lon",
    "lat",
    "human_damage_perception",
)

NUMERIC_COLUMNS = ("score", "trees", "trash", "building", "water", "lon", "lat")
