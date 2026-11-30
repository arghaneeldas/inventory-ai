"""Tests for classical reorder policy calculations."""

import math

import numpy as np
import pandas as pd

import src.classical_policy as classical_policy
from src.classical_policy import (
    calculate_classical_policy,
    capped_order_quantity,
    economic_order_quantity,
    reorder_point,
)


def test_reorder_point_worked_example() -> None:
    assert reorder_point(d_bar=20, lead_time=5, safety_stock=30) == 130


def test_eoq_formula_and_minimum_quantity() -> None:
    expected = math.ceil(math.sqrt(2 * (20 * 365) * 50 / (0.25 * 10)))
    assert economic_order_quantity(20, 10, 50, 0.25) == expected
    assert economic_order_quantity(0, 0, 50, 0.25) == 1


def test_order_quantity_is_capped_by_shelf_life() -> None:
    assert capped_order_quantity(500, 10, 28) == 280
    assert capped_order_quantity(500, 0, 28) == 1
    assert capped_order_quantity(500, 29 / 14, 28) == 58


def test_items_without_training_history_get_explicit_cold_start_policy(monkeypatch) -> None:
    monkeypatch.setattr(
        classical_policy,
        "shipping_mode_frequencies",
        lambda config: pd.Series([1.0], index=["Standard Class"]),
    )
    monkeypatch.setattr(
        classical_policy,
        "load_shipping_data",
        lambda config: pd.DataFrame({
            "Shipping Mode": ["Standard Class"],
            "Days for shipping (real)": [4],
            "Late_delivery_risk": [0],
        }),
    )
    demand = pd.DataFrame({
        "id": ["EARLY", "EARLY", "LATE"],
        "d_num": [1, 2, 3],
        "sales": [2.0, 4.0, 7.0],
        "sell_price": [10.0, 10.0, 20.0],
    })
    config = {
        "split": {"train_end": 2},
        "inventory": {
            "target_service_level": 0.95,
            "holding_rate_annual": 0.25,
            "order_cost": 5.0,
            "max_days_supply": 28,
            "lookback_days": 182,
        },
    }

    policy = calculate_classical_policy(demand, config)
    cold_start = policy.loc[policy["id"] == "LATE"].iloc[0]

    assert len(policy) == 2
    assert cold_start["d_bar"] == 0.0
    assert cold_start["sigma_d"] == 0.0
    assert np.isfinite(cold_start["EOQ"])


def test_as_of_lookback_excludes_later_sales(monkeypatch) -> None:
    shipping_data = pd.DataFrame({
        "Shipping Mode": ["Standard Class", "Standard Class"],
        "Days for shipping (real)": [3.0, 5.0],
        "Late_delivery_risk": [0.0, 1.0],
    })
    monkeypatch.setattr(
        classical_policy,
        "shipping_mode_frequencies",
        lambda config: pd.Series([1.0], index=["Standard Class"]),
    )
    monkeypatch.setattr(
        classical_policy,
        "load_shipping_data",
        lambda config: shipping_data,
    )
    demand = pd.DataFrame({
        "id": ["ITEM"] * 4,
        "d_num": [10, 11, 12, 13],
        "sales": [1.0, 3.0, 1000.0, 2000.0],
        "sell_price": [10.0] * 4,
    })
    config = {
        "split": {"train_end": 100},
        "inventory": {
            "target_service_level": 0.95,
            "holding_rate_annual": 0.25,
            "order_cost": 5.0,
            "max_days_supply": 28,
            "lookback_days": 2,
        },
    }

    policy = calculate_classical_policy(demand, config, as_of_day=11)

    assert policy.loc[0, "d_bar"] == 2.0
