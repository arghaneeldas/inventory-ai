"""Tests for daily inventory simulation."""

import numpy as np
import pandas as pd

import src.simulator as simulator


def _patch_external_lead_time(monkeypatch) -> None:
    monkeypatch.setattr(
        simulator,
        "shipping_mode_frequencies",
        lambda config: pd.Series([1.0], index=["Standard Class"]),
    )
    monkeypatch.setattr(
        simulator,
        "assign_shipping_mode",
        lambda item_id, frequencies: "Standard Class",
    )
    monkeypatch.setattr(
        simulator,
        "sample_lead_time",
        lambda rng, mode=None: 2,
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
