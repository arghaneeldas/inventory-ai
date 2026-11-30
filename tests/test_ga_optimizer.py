"""Tests for cluster gene application and GA fitness semantics."""

import numpy as np
import pandas as pd

from src.ga_optimizer import (
    _fitness_value,
    _genes_from_solution,
    _policy_metrics,
    build_policy_from_stats,
)


def _stats() -> pd.DataFrame:
    return pd.DataFrame({
        "id": ["A", "B"],
        "d_bar": [2.0, 1.0],
        "sigma_d": [3.0, 2.0],
        "L": [4.0, 2.0],
        "sigma_L": [1.0, 0.5],
        "supplier_delay_risk": [0.7, 0.2],
        "EOQ": [15.0, 100.0],
    })


def _segments() -> pd.DataFrame:
    return pd.DataFrame({
        "id": ["A", "B"],
        "cluster": [0, 1],
        "abc": ["A", "C"],
    })


def test_cluster_genes_apply_requested_safety_stock_rop_and_quantity() -> None:
    genes = {0: (2.0, 10.0), 1: (1.0, 20.0)}

    policy = build_policy_from_stats(_stats(), _segments(), genes).set_index("id")
    expected_a_ss = 2.0 * np.sqrt(4.0 * 3.0**2 + 2.0**2 * 1.0**2)
    expected_b_ss = np.sqrt(2.0 * 2.0**2 + 1.0**2 * 0.5**2)

    assert np.isclose(policy.loc["A", "SS"], expected_a_ss)
    assert np.isclose(policy.loc["A", "ROP"], 2.0 * 4.0 + expected_a_ss)
    assert policy.loc["A", "Q"] == 20
    assert np.isclose(policy.loc["B", "SS"], expected_b_ss)
    assert policy.loc["B", "Q"] == 20


def test_kb_increases_only_high_supplier_safety_stock_and_classical_caps_q() -> None:
    classical = build_policy_from_stats(
        _stats(),
        _segments(),
        use_abc_service_levels=True,
        apply_supplier_kb=True,
        classical_order_quantity=True,
    ).set_index("id")
    plain_classical = build_policy_from_stats(
        _stats(),
        _segments(),
        classical_order_quantity=True,
    ).set_index("id")

    expected_a = 2.053748910631823 * np.sqrt(40.0) * 1.2
    expected_b = 1.2815515655446004 * np.sqrt(8.25)
    assert np.isclose(classical.loc["A", "SS"], expected_a)
    assert np.isclose(classical.loc["B", "SS"], expected_b)
    assert np.isclose(
        plain_classical.loc["A", "SS"],
        1.645 * np.sqrt(40.0),
    )
    assert classical.loc["A", "Q"] == 15
    assert classical.loc["B", "Q"] == 28


def test_gene_vector_is_interpreted_as_z_and_q_days_pairs() -> None:
    genes = _genes_from_solution(
        np.array([1.2, 14.0, 2.4, 42.0]),
        [3, 5],
    )

    assert genes == {3: (1.2, 14.0), 5: (2.4, 42.0)}


def test_fitness_penalty_is_one_million_per_unit_fill_rate_gap() -> None:
    assert np.isclose(_fitness_value(100.0, 0.94, 1_000_000), -10_100.0)
    assert _fitness_value(100.0, 0.95, 1_000_000) == -100.0


def test_policy_metrics_separate_total_from_cluster_rows() -> None:
    daily = pd.DataFrame({
        "id": ["A", "A", "B", "B"],
        "demand": [2.0, 2.0, 3.0, 3.0],
        "served": [2.0, 1.0, 3.0, 2.0],
        "stockout": [0, 1, 0, 1],
        "on_hand": [4.0, 3.0, 6.0, 4.0],
        "holding_cost": [1.0, 1.0, 2.0, 2.0],
        "ordering_cost": [0.0, 0.0, 5.0, 0.0],
        "stockout_penalty_cost": [0.0, 1.0, 0.0, 1.0],
    })

    metrics = _policy_metrics(
        daily,
        pd.Series({"A": "Top sellers", "B": "Slow movers"}),
        "GA",
        42,
    )
    total = next(row for row in metrics if row["cluster_name"] == "ALL")

    assert total["fill_rate"] == 8 / 10
    assert total["stockout_days"] == 2
    assert total["total_cost"] == 13.0
