"""Tests for forward stock-out labels."""

import pandas as pd

from src.risk_model import add_stockout_labels


def test_label_looks_ahead_seven_days_and_drops_incomplete_tail() -> None:
    daily = pd.DataFrame({
        "id": ["ITEM"] * 12,
        "d_num": list(range(1, 13)),
        "lost_sales": [0.0] * 9 + [1.0] + [0.0] * 2,
    })

    labelled = add_stockout_labels(daily, (1, 12))

    assert labelled["d_num"].max() == 5
    assert labelled.loc[labelled["d_num"] == 1, "stockout_next_7"].iloc[0] == 0
    assert labelled.loc[labelled["d_num"] == 3, "stockout_next_7"].iloc[0] == 1
    assert labelled.loc[labelled["d_num"] == 5, "stockout_next_7"].iloc[0] == 1
