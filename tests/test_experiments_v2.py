import pandas as pd

from prepstreet.experiments import EXCLUDED_FEATURE_PREFIXES, tabular_features
from prepstreet.semantic_labels import CATEGORY_PATTERNS, pattern_hits


def test_tabular_features_drop_best_track_eval_only_columns() -> None:
    frame = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "forecast_min_distance_km": ["168.1", "168.4"],
            "best_track_eval_only_min_distance_km": ["244.1", "244.3"],
            "best_track_eval_only_closest_maxwind_kt": ["70", "105"],
        }
    )

    features = tabular_features(frame, prefix="hazard")

    assert "hazard_forecast_min_distance_km" in features.columns
    assert not any(
        column.startswith(f"hazard_{prefix}")
        for prefix in EXCLUDED_FEATURE_PREFIXES
        for column in features.columns
    )


def test_pattern_hits_respects_negated_clauses() -> None:
    flooding = CATEGORY_PATTERNS["flooding"]
    assert pattern_hits(flooding, "The street is flooded near the shore.")
    assert not pattern_hits(flooding, "There is no flooding in the scene.")
    assert pattern_hits(flooding, "There is no debris, but the yard is flooded.")


def test_pattern_hits_fallen_trees_direction_agnostic() -> None:
    trees = CATEGORY_PATTERNS["fallen_trees"]
    assert pattern_hits(trees, "A large tree has fallen across the yard.")
    assert pattern_hits(trees, "Downed branches everywhere.")
    assert not pattern_hits(trees, "The trees remain standing and intact.")
