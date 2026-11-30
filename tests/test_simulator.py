"""Tests for daily inventory simulation."""

import numpy as np
import pandas as pd

import src.simulator as simulator


def _patch_external_lead_time(monkeypatch) -> None:
    monkeypatch.setattr(
        simulator,
        "load_shipping_data",
        lambda config: pd.DataFrame({
            "Shipping Mode": ["Standard Class"],
            "Days for shipping (real)": [2],
        }),
    )
    monkeypatch.setattr(
        simulator,
        "assign_shipping_mode",
        lambda item_id, frequencies: "Standard Class",
    )
def _demand(sales: list[float]) -> pd.DataFrame:
    return pd.DataFrame({
        "id": ["ITEM_1"] * len(sales),
        "d_num": list(range(10, 10 + len(sales))),
        "sales": sales,
        "sell_price": [10.0] * len(sales),
    })


def test_zero_demand_has_no_stockouts(monkeypatch) -> None:
    _patch_external_lead_time(monkeypatch)
    policy = pd.DataFrame([{
        "id": "ITEM_1",
        "d_bar": 0.0,
        "L": 2.0,
        "ROP": 1.0,
        "EOQ": 1,
    }])

    daily, summary = simulator.simulate(
        policy,
        _demand([0.0, 0.0, 0.0]),
        (10, 12),
        np.random.default_rng(42),
    )

    assert daily["stockout"].sum() == 0
    assert "pending_quantity" in daily
    assert (daily["inventory_position"] >= daily["on_hand"]).all()
    assert summary.loc[summary["id"] == "TOTAL", "fill_rate"].iloc[0] == 1.0


def test_infinite_stock_has_fill_rate_one(monkeypatch) -> None:
    _patch_external_lead_time(monkeypatch)
    policy = pd.DataFrame([{
        "id": "ITEM_1",
        "d_bar": 1.0,
        "L": 2.0,
        "ROP": 1_000_000.0,
        "EOQ": 1_000_000,
    }])

    _, summary = simulator.simulate(
        policy,
        _demand([1.0, 2.0, 3.0]),
        (10, 12),
        np.random.default_rng(42),
    )

    assert summary.loc[summary["id"] == "TOTAL", "fill_rate"].iloc[0] == 1.0


def test_policy_as_of_day_precedes_evaluation_window(monkeypatch) -> None:
    captured = {}
    monkeypatch.setattr(
        simulator,
        "calculate_classical_policy",
        lambda demand_df, config, as_of_day: captured.update(as_of_day=as_of_day),
    )

    simulator.build_policy_for_window(
        _demand([0.0, 0.0, 0.0]),
        (12, 20),
        {"split": {}},
    )

    assert captured["as_of_day"] == 11
