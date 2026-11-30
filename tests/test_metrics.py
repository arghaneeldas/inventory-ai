"""Tests for reusable inventory metrics."""

import pytest

from src.metrics import fill_rate, rmse, wape


def test_wape_hand_computed() -> None:
    assert wape([100, 200], [90, 210]) == pytest.approx(20 / 300)


def test_wape_empty_demand() -> None:
    assert wape([0, 0], [0, 0]) == 0.0
    assert wape([0, 0], [1, 0]) == float("inf")


def test_rmse_hand_computed() -> None:
    assert rmse([1, 2, 3], [1, 3, 2]) == pytest.approx((2 / 3) ** 0.5)


def test_fill_rate_hand_computed() -> None:
    assert fill_rate([8, 12], [10, 15]) == pytest.approx(20 / 25)


def test_fill_rate_zero_demand() -> None:
    assert fill_rate([0, 0], [0, 0]) == 1.0
