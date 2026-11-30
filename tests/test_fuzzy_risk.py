"""Tests for buffer-day fuzzy scoring and its Hybrid variant."""

import numpy as np
import pandas as pd

from src.fuzzy_risk import (
    _build_fuzzy_system,
    build_fuzzy_inputs,
    model_spec,
    normalize_supplier_delay,
    score,
    score_dataframe,
    score_hybrid,
    score_many,
)


def _shipping_data() -> pd.DataFrame:
    return pd.DataFrame({
        "Shipping Mode": [
            "Standard Class",
            "Same Day",
            "Second Class",
            "First Class",
        ],
        "Late_delivery_risk": [0.2, 0.4, 0.6, 0.8],
    })


def test_extreme_buffer_inputs_produce_low_and_critical_risk() -> None:
    low_score, low_label = score(30, 0, 0)
    critical_score, critical_label = score(-10, 3, 1)

    assert low_label == "LOW"
    assert critical_label == "CRITICAL"
    assert 0 <= low_score <= 100
    assert 0 <= critical_score <= 100


def test_vectorized_scores_are_clipped_and_labels_match_scalar() -> None:
    scores, labels = score_many(
        np.array([-20.0, 5.0, 40.0]),
        np.array([-1.0, 1.0, 4.0]),
        np.array([-1.0, 0.5, 2.0]),
    )

    assert np.all((scores >= 0) & (scores <= 100))
    for index, values in enumerate(((-20, -1, -1), (5, 1, 0.5), (40, 4, 2))):
        scalar_score, scalar_label = score(*values)
        assert scores[index] == scalar_score
        assert labels[index] == scalar_label


def test_hybrid_ml_risk_adjusts_the_base_fuzzy_level() -> None:
    low_ml_score, low_ml_label = score_hybrid(30, 1, 0.5, 0.0)
    high_ml_score, high_ml_label = score_hybrid(30, 1, 0.5, 1.0)

    assert low_ml_label == "LOW"
    assert high_ml_label in {"MEDIUM", "HIGH"}
    assert high_ml_score > low_ml_score


def test_dataframe_wrapper_preserves_index_and_has_27_base_rules() -> None:
    frame = pd.DataFrame(
        {
            "buffer_days": [-8.0, 3.0, 20.0],
            "demand_trend": [0.8, 1.0, 1.2],
            "supplier_delay": [0.2, 0.5, 0.8],
            "ml_risk": [0.1, 0.5, 0.9],
        },
        index=[4, 8, 12],
    )

    result = score_dataframe(frame)
    buffer_terms = {spec[0] for spec in _build_fuzzy_system()["rule_specs"]}

    assert result.index.tolist() == [4, 8, 12]
    assert set(result["risk_label"]).issubset({"LOW", "MEDIUM", "HIGH", "CRITICAL"})
    assert set(result["hybrid_label"]).issubset(
        {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
    )
    assert buffer_terms == {"SHORT", "TIGHT", "SAFE"}
    assert len(model_spec()["base_rules"]) == 27
    assert len(model_spec()["hybrid_rules"]) == 81


def test_base_rule_consequents_match_level_adjustment_table() -> None:
    rules = {
        (
            rule["buffer_days"],
            rule["demand_trend"],
            rule["supplier_delay"],
        ): rule["risk"]
        for rule in model_spec()["base_rules"]
    }

    assert rules[("SHORT", "FALLING", "UNLIKELY")] == "MEDIUM"
    assert rules[("SHORT", "FALLING", "LIKELY")] == "HIGH"
    assert rules[("TIGHT", "STABLE", "LIKELY")] == "HIGH"
    assert rules[("SAFE", "RISING", "LIKELY")] == "HIGH"
    assert rules[("SAFE", "FALLING", "LIKELY")] == "LOW"


def test_buffer_formula_clips_values_and_normalizes_supplier_modes() -> None:
    features = pd.DataFrame({
        "inventory_position": [20.0, 0.0],
        "rolling_demand_mean_7": [2.0, 0.0],
        "rolling_demand_mean_28": [2.0, 0.0],
        "lead_time_mean": [5.0, 4.0],
        "supplier_delay_risk": [0.2, 0.8],
    })
    shipping = _shipping_data()

    inputs = build_fuzzy_inputs(features, [0.1, 0.9], shipping)
    mode_scale = normalize_supplier_delay(
        shipping["Late_delivery_risk"].to_numpy(),
        shipping,
    )

    assert inputs["buffer_days"].tolist() == [5.0, -4.0]
    assert inputs["demand_trend"].tolist() == [1.0, 1.0]
    assert inputs["supplier_delay"].tolist() == [0.0, 1.0]
    np.testing.assert_allclose(mode_scale, [0.0, 1 / 3, 2 / 3, 1.0])
