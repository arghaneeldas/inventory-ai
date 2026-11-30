"""Tests for pre-evaluation item segmentation."""

import numpy as np
import pandas as pd

from src.segmentation import SEGMENT_FEATURES, _name_clusters, segment_items


def _frame() -> pd.DataFrame:
    rows = []
    for item in range(8):
        for day in range(1, 365):
            if item == 0:
                sales = 0
            elif item == 1:
                sales = 1
            elif item == 2:
                sales = 8 if day % 7 == 0 else 0
            elif item == 3:
                sales = 1 + ((day - 1) // 7) % 8
            else:
                sales = (item + day % (item + 2)) % 5
            rows.append({
                "id": f"ITEM_{item}",
                "d_num": day,
                "sales": float(sales),
                "sell_price": float(2 + item),
            })
    return pd.DataFrame(rows)


def _config() -> dict:
    return {
        "seed": 42,
        "segmentation": {
            "window_start": 1,
            "window_end": 364,
            "abc_cuts": [0.80, 0.95],
            "xyz_cuts": [0.5, 1.0],
            "k_range": [3, 4],
        },
    }


def test_zero_sales_item_is_class_cz_and_future_sales_do_not_change_segments() -> None:
    original = _frame()
    future = pd.DataFrame({
        "id": [f"ITEM_{item}" for item in range(8)],
        "d_num": [365] * 8,
        "sales": [10000.0] * 8,
        "sell_price": [1000.0] * 8,
    })

    segments, _, _, _, _, _ = segment_items(original, _config())
    with_future, _, _, _, _, _ = segment_items(
        pd.concat([original, future], ignore_index=True),
        _config(),
    )
    zero_item = segments.loc[segments["id"] == "ITEM_0"].iloc[0]

    assert zero_item["abc"] == "C"
    assert zero_item["xyz"] == "Z"
    pd.testing.assert_frame_equal(
        segments[["id", "abc", "xyz", *SEGMENT_FEATURES]].reset_index(drop=True),
        with_future[["id", "abc", "xyz", *SEGMENT_FEATURES]].reset_index(drop=True),
    )
    assert np.isfinite(segments[SEGMENT_FEATURES].to_numpy()).all()


def test_cluster_names_follow_requested_priority() -> None:
    profiles = pd.DataFrame({
        "cluster": [0, 1, 2, 3, 4, 5],
        "mean_daily_demand": [10, 4, 3, 2, 5, 1],
        "mean_price": [1, 10, 2, 1, 2, 1],
        "pct_zero_days": [0.1, 0.2, 0.9, 0.3, 0.4, 0.5],
        "trend_slope": [0.1, 0.2, 0.0, -0.5, 0.3, 0.1],
    })

    names = _name_clusters(profiles)

    assert names == {
        0: "Top sellers",
        1: "Premium mid-sellers",
        2: "Rare sellers",
        3: "Declining / erratic",
        4: "Regular sellers",
        5: "Slow movers",
    }
