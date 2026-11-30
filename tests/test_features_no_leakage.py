"""Tests for leakage-safe feature construction."""

import numpy as np
import pandas as pd

from src.features import build_features


def _synthetic_frame() -> pd.DataFrame:
    """Create two items with 120 daily observations."""
    rows = []
    start = pd.Timestamp("2011-01-29")
    for item_number in (1, 2):
        item_id = f"ITEM_{item_number}"
        for day in range(1, 121):
            rows.append({
                "id": item_id,
                "item_id": item_id,
                "dept_id": "DEPT",
                "store_id": "STORE",
                "d_num": day,
                "date": start + pd.Timedelta(days=day - 1),
                "sales": float((day + item_number) % 5),
                "sell_price": float(10 + item_number),
                "wday": ((day - 1) % 7) + 1,
                "month": (start + pd.Timedelta(days=day - 1)).month,
                "year": (start + pd.Timedelta(days=day - 1)).year,
                "snap_CA": int(day % 7 in (1, 2)),
                "event_type_1": "NoEvent",
            })
    return pd.DataFrame(rows)


def test_sales_change_does_not_affect_features_through_day_107() -> None:
    config = {
        "split": {"train_end": 79},
        "sample": {},
    }
    original = _synthetic_frame()
    changed = original.copy()
    changed.loc[
        (changed["id"] == "ITEM_1") & (changed["d_num"] == 80),
        "sales",
    ] = 999.0

    before = build_features(original, config)
    after = build_features(changed, config)
    before = before.loc[before["d_num"] <= 107].sort_values(["id", "d_num"])
    after = after.loc[after["d_num"] <= 107].sort_values(["id", "d_num"])

    feature_columns = [
        column
        for column in before.columns
        if column.startswith("lag_")
        or column.startswith("rolling_")
        or column.startswith("zero")
        or column.startswith("item_mean_sales")
        or column.startswith("store_mean_sales")
    ]
    for column in feature_columns:
        np.testing.assert_array_equal(before[column].to_numpy(), after[column].to_numpy())


def test_test_period_sales_do_not_change_target_encodings() -> None:
    config = {
        "split": {"train_end": 90},
        "sample": {},
    }
    original = _synthetic_frame()
    changed = original.copy()
    changed.loc[
        (changed["d_num"] > 90) & (changed["d_num"] <= 120),
        "sales",
    ] = 999.0

    before = build_features(original, config)
    after = build_features(changed, config)

    np.testing.assert_array_equal(
        before["item_mean_sales_train"].to_numpy(),
        after["item_mean_sales_train"].to_numpy(),
    )
    np.testing.assert_array_equal(
        before["store_mean_sales_train"].to_numpy(),
        after["store_mean_sales_train"].to_numpy(),
    )
