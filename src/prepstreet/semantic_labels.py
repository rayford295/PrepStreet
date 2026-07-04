"""Fine-grained damage semantic labels extracted from post-disaster descriptions."""

from __future__ import annotations

import json
from pathlib import Path
import re

import pandas as pd


DAMAGE_CATEGORIES = (
    "structural_damage",
    "fallen_trees",
    "debris",
    "road_blockage",
    "power_infrastructure",
    "flooding",
    "accessibility_disruption",
)

# Keyword rules are a first-pass weak-labeling step. Final paper-grade semantic
# evaluation should rely on the human-verified subset exported alongside them.
CATEGORY_PATTERNS = {
    "structural_damage": re.compile(
        r"roof|wall|collaps|destro|demolish|structur|siding|shattered|broken window|"
        r"damaged (?:house|home|building|structure)|(?:house|home|building|structure)[^.]{0,30}damag",
        re.IGNORECASE,
    ),
    "fallen_trees": re.compile(
        r"(?:fall|fell|fallen|down|downed|uproot|snap|topple|broken)[^.]{0,40}(?:tree|branch|limb|palm|trunk)|"
        r"(?:tree|branch|limb|palm|trunk)[^.]{0,40}(?:fall|fell|fallen|down|downed|uproot|snap|topple|broken)",
        re.IGNORECASE,
    ),
    "debris": re.compile(
        r"debris|trash|rubble|wreckage|litter|garbage|scattered|pile[sd]? of|clutter",
        re.IGNORECASE,
    ),
    "road_blockage": re.compile(
        r"block(?:ed|ing|age)?[^.]{0,30}(?:road|street|lane|path|driveway)|"
        r"(?:road|street|lane|path|driveway)[^.]{0,30}block|obstruct|across the (?:road|street)|impassable",
        re.IGNORECASE,
    ),
    "power_infrastructure": re.compile(
        r"power ?line|power pole|utility pole|electric|transformer|wire[sd]? (?:down|hanging|dangling)|"
        r"downed (?:power|utility|electric)|cable",
        re.IGNORECASE,
    ),
    "flooding": re.compile(
        r"flood|standing water|inundat|submerg|storm surge|waterlogged|water (?:on|over|covering)[^.]{0,20}(?:road|street|ground|yard)",
        re.IGNORECASE,
    ),
    "accessibility_disruption": re.compile(
        r"inaccessib|impassable|no longer accessible|cannot (?:pass|access|enter)|closed (?:road|street)|"
        r"access[^.]{0,20}(?:lost|limit|disrupt|restrict)",
        re.IGNORECASE,
    ),
}


NEGATION_PATTERN = re.compile(
    r"\b(?:no|not|without|free of|lacks?|absen[ct]\w*|intact|undamaged|unaffected|"
    r"remains? (?:standing|intact|unchanged)|isn't|aren't|doesn't|don't)\b",
    re.IGNORECASE,
)


def pattern_hits(pattern: re.Pattern, text: str) -> bool:
    """Match pattern against text, discarding matches inside a negated clause."""
    for clause in re.split(r"[.;\n]|,\s*(?:while|whereas|but)\s+", text):
        if pattern.search(clause) and not NEGATION_PATTERN.search(clause):
            return True
    return False


def build_semantic_labels(
    annotations_xlsx: str | Path = "data/reference/annotations/llm_human_damage_annotations.xlsx",
    locations_csv: str | Path = "data/reference/bi_temporal_hurricane/Location.csv",
    output_dir: str | Path = "data/reference/semantic_labels",
    metadata_out: str | Path = "metadata/semantic_labels_profile.json",
    verification_samples_per_category: int = 20,
    seed: int = 13,
) -> dict:
    """Weak-label the seven proposal damage categories from human and LLM text."""

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    annotations = pd.read_excel(annotations_xlsx, dtype=str).fillna("")
    locations = pd.read_csv(locations_csv, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    locations["root_basename"] = locations["root"].map(lambda value: Path(str(value)).name)
    annotations["root_basename"] = annotations["root"].map(lambda value: Path(str(value)).name)

    merged = annotations.merge(
        locations[["root_basename", "summary", "contrast"]],
        on="root_basename",
        how="left",
    )

    rows = []
    for _, record in merged.iterrows():
        human_text = str(record.get("txt_content-human", ""))
        llm_text = " ".join(
            str(record.get(column, "")) for column in ("summary_contrast-llm", "summary", "contrast")
        )
        row = {"sample_id": record["root_basename"]}
        for category in DAMAGE_CATEGORIES:
            pattern = CATEGORY_PATTERNS[category]
            human_hit = int(pattern_hits(pattern, human_text))
            llm_hit = int(pattern_hits(pattern, llm_text))
            row[f"{category}_human"] = human_hit
            row[f"{category}_llm"] = llm_hit
            row[f"{category}_any"] = int(human_hit or llm_hit)
        rows.append(row)
    labels = pd.DataFrame(rows)

    labels_path = out_dir / "damage_semantic_labels.csv"
    labels.to_csv(labels_path, index=False)

    verification = build_verification_sample(
        labels, merged, samples_per_category=verification_samples_per_category, seed=seed
    )
    verification_path = out_dir / "verification_sample.csv"
    verification.to_csv(verification_path, index=False)

    prevalence = {
        category: {
            "human": int(labels[f"{category}_human"].sum()),
            "llm": int(labels[f"{category}_llm"].sum()),
            "any": int(labels[f"{category}_any"].sum()),
            "human_llm_agreement": round(
                float((labels[f"{category}_human"] == labels[f"{category}_llm"]).mean()), 4
            ),
        }
        for category in DAMAGE_CATEGORIES
    }

    payload = {
        "annotations_xlsx": str(annotations_xlsx),
        "locations_csv": str(locations_csv),
        "sample_count": int(len(labels)),
        "labeling_method": "keyword-rule weak labels over human and LLM descriptions",
        "categories": list(DAMAGE_CATEGORIES),
        "prevalence": prevalence,
        "verification_sample_rows": int(len(verification)),
        "files": {
            "damage_semantic_labels": labels_path.as_posix(),
            "verification_sample": verification_path.as_posix(),
        },
        "notes": [
            "Human-text labels are the primary evaluation reference; LLM-text labels expand training coverage.",
            "verification_sample.csv is a stratified subset for manual audit before paper-grade evaluation.",
        ],
    }
    metadata_path = Path(metadata_out)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def build_verification_sample(
    labels: pd.DataFrame,
    merged: pd.DataFrame,
    samples_per_category: int,
    seed: int,
) -> pd.DataFrame:
    text_lookup = merged.set_index("root_basename")
    picks = []
    for category in DAMAGE_CATEGORIES:
        for value in (1, 0):
            subset = labels[labels[f"{category}_human"].eq(value)]
            take = subset.sample(min(len(subset), samples_per_category // 2), random_state=seed)
            for _, row in take.iterrows():
                record = text_lookup.loc[row["sample_id"]]
                picks.append(
                    {
                        "sample_id": row["sample_id"],
                        "category": category,
                        "rule_label_human": value,
                        "human_text": str(record.get("txt_content-human", ""))[:500],
                        "llm_text": str(record.get("summary_contrast-llm", ""))[:500],
                        "manual_verdict": "",
                    }
                )
    return pd.DataFrame(picks)
