"""Reusable forecast and inventory metrics."""

import numpy as np
from numpy.typing import ArrayLike


def wape(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Return weighted absolute percentage error."""
    actual = np.asarray(y_true, dtype=np.float64).ravel()
    predicted = np.asarray(y_pred, dtype=np.float64).ravel()
    if actual.size != predicted.size:
        raise ValueError("y_true and y_pred must have the same length")

    denominator = np.abs(actual).sum()
    if denominator == 0.0:
        return 0.0 if np.abs(actual - predicted).sum() == 0.0 else float("inf")
    return float(np.abs(actual - predicted).sum() / denominator)


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Return root mean squared error."""
    actual = np.asarray(y_true, dtype=np.float64).ravel()
    predicted = np.asarray(y_pred, dtype=np.float64).ravel()
    if actual.size != predicted.size:
        raise ValueError("y_true and y_pred must have the same length")
    if actual.size == 0:
        raise ValueError("RMSE requires at least one value")
    return float(np.sqrt(np.mean(np.square(actual - predicted))))


def fill_rate(served: ArrayLike, demand: ArrayLike) -> float:
    """Return the proportion of demand served."""
    served_values = np.asarray(served, dtype=np.float64).ravel()
    demand_values = np.asarray(demand, dtype=np.float64).ravel()
    if served_values.size != demand_values.size:
        raise ValueError("served and demand must have the same length")
    if served_values.size == 0:
        raise ValueError("Fill rate requires at least one value")

    total_demand = demand_values.sum()
    if total_demand == 0.0:
        return 1.0
    if np.any(served_values < 0.0) or np.any(demand_values < 0.0):
        raise ValueError("served and demand values must be non-negative")
    if np.any(served_values > demand_values):
        raise ValueError("served cannot exceed demand")
    return float(served_values.sum() / total_demand)
