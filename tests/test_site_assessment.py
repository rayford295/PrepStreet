import json
from pathlib import Path

from prepstreet.site_assessment import DEFAULT_PROBE_PATH, predict_severity

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_predict_severity_is_a_probability_distribution():
    probe = json.loads((REPO_ROOT / DEFAULT_PROBE_PATH).read_text(encoding="utf-8"))
    n_features = len(probe["feature_columns"])
    embedding = {"point": [0.01] * (n_features // 2), "neighborhood": [0.01] * (n_features // 2)}
    result = predict_severity(probe, embedding)
    assert result["predicted_severity"] in probe["classes"]
    assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-9
    assert all(0.0 <= value <= 1.0 for value in result["probabilities"].values())


def test_probe_records_reference_cv_and_training_event():
    probe = json.loads((REPO_ROOT / DEFAULT_PROBE_PATH).read_text(encoding="utf-8"))
    assert probe["feature_set"] == "alphaearth_overhead"
    assert "0.5972" in probe["reference_grouped_cv_macro_f1"]
    assert "Milton" in probe["training_event"]
