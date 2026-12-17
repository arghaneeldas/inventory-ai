"""Tests for the inventory forward-chaining knowledge base."""

import numpy as np
import pytest

from src.knowledge_base import RULES, _best_f1_threshold, infer


def _fired(trace: list[str], rule_number: int) -> bool:
    return any(name.startswith(f"Rule {rule_number}:") for name in trace)


def test_rule_1_reorders_only_below_rop_without_pending_order() -> None:
    inferred, trace = infer({"stock": 5, "ROP": 10, "pending_order": False})
    assert inferred["reorder"] is True
    assert "Reorder" in inferred["actions"]
    assert _fired(trace, 1)

    _, pending_trace = infer({
        "stock": 5,
        "ROP": 10,
        "pending_quantity": 2,
    })
    assert not _fired(pending_trace, 1)


@pytest.mark.parametrize(
    ("abc", "expected"),
    [("A", 0.98), ("B", 0.95), ("C", 0.90)],
)
def test_rule_2_sets_abc_service_levels(abc: str, expected: float) -> None:
    inferred, trace = infer({"abc": abc})
    assert inferred["service_level"] == expected
    assert _fired(trace, 2)


def test_rule_3_selects_intermittent_method_for_z_class() -> None:
    inferred, trace = infer({"xyz": "Z"})
    assert inferred["use_intermittent_method"] is True
    assert _fired(trace, 3)


def test_rule_4_increases_safety_stock_for_risky_supplier() -> None:
    inferred, trace = infer({"supplier_risk": 0.7})
    assert inferred["safety_stock_increase_pct"] == 20
    assert _fired(trace, 4)


def test_rule_5_requires_linear_engine_critical_fact_to_chain() -> None:
    _, preexisting_level_trace = infer({
        "abc": "A",
        "risk_level": "CRITICAL",
    })
    assert not _fired(preexisting_level_trace, 5)

    inferred, trace = infer({
        "abc": "A",
        "linear_risk_label": "CRITICAL",
    })
    assert inferred["risk_level"] == "CRITICAL"
    assert inferred["expedite"] is True
    assert _fired(trace, 5)


@pytest.mark.parametrize("risk_level", ["HIGH", "CRITICAL"])
def test_rule_6_alerts_on_high_or_critical_risk(risk_level: str) -> None:
    inferred, trace = infer({"risk_level": risk_level})
    assert inferred["alert"] is True
    assert _fired(trace, 6)


def test_rule_7_flags_c_class_stock_above_three_eoq() -> None:
    inferred, trace = infer({"abc": "C", "stock": 31, "EOQ": 10})
    assert inferred["overstock"] is True
    assert _fired(trace, 7)


def test_all_seven_rules_include_first_order_logic_text() -> None:
    assert len(RULES) == 7
    assert all(rule.fol and "->" in rule.fol for rule in RULES)


def test_f1_threshold_is_selected_from_observed_scores() -> None:
    threshold = _best_f1_threshold(
        labels=np.array([0, 1, 1, 0]),
        scores=np.array([0.1, 0.8, 0.4, 0.2]),
    )

    assert threshold == 0.4
