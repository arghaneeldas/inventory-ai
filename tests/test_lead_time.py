"""Tests for deterministic mode assignment and lead-time sampling."""

import numpy as np
import pandas as pd

from src.lead_time import assign_shipping_mode, sample_lead_time


def test_shipping_mode_assignment_is_deterministic() -> None:
    frequencies = pd.Series(
        [0.5, 0.5],
        index=["First Class", "Standard Class"],
    )
    assert assign_shipping_mode("ITEM_1", frequencies) == assign_shipping_mode(
        "ITEM_1", frequencies
    )


def test_sampled_lead_time_is_at_least_one_day() -> None:
    lead_time = sample_lead_time(np.random.default_rng(42))
    assert lead_time >= 1
