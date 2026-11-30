"""Tests for horizon-shift feature leakage boundaries."""

import pandas as pd
import pytest

from src.features import build_features


def _synthetic_frame() -> pd.DataFrame:
    """Create two items with 120 daily observations."""
    rows = []
    start = pd.Timestamp("2011-01-29")
    for item_number in (1, 2):
        item_id = f"ITEM_{item_number}"
        for day in range(1, 121):
            date = start + pd.Timedelta(days=day - 1)
            rows.append({
                "id": item_id,
                "item_id": item_id,
                "dept_id": "DEPT",
                "store_id": "STORE",
                "d_num": day,
                "date": date,
                "sales": float((day + item_number) % 5),
                "sell_price": float(10 + item_number),
                "wday": ((day - 1) % 7) + 1,
                "month": date.month,
                "year": date.year,
                "snap_CA": int(day % 7 in (1, 2)),
                "event_type_1": "NoEvent",
            })
    return pd.DataFrame(rows)


@pytest.mark.parametrize("shift", [7, 14, 21, 28])
def test_sales_change_respects_horizon_shift_boundary(shift: int) -> None:
    config = {"split": {"train_end": 79}}
    original = _synthetic_frame()
    changed = original.copy()
    changed.loc[
        (changed["id"] == "ITEM_1") & (changed["d_num"] == 80),
        "sales",
    ] = 999.0

    before = build_features(original, config, shift)
    after = build_features(changed, config, shift)
    through_day = 80 + shift - 1
    before = before.loc[
        (before["id"] == "ITEM_1") & (before["d_num"] <= through_day)
    ].drop(columns="sales").reset_index(drop=True)
    after = after.loc[
        (after["id"] == "ITEM_1") & (after["d_num"] <= through_day)
    ].drop(columns="sales").reset_index(drop=True)

    pd.testing.assert_frame_equal(before, after)
