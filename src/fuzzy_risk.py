"""Mamdani fuzzy inventory risk rules.

Base engine rules (buffer_days AND demand_trend AND supplier_delay -> risk):

| Buffer | Trend  | Supplier | Risk     |
|--------|--------|----------|----------|
| SHORT  | FALLING| UNLIKELY | MEDIUM   |
| SHORT  | FALLING| POSSIBLE | MEDIUM   |
| SHORT  | FALLING| LIKELY   | HIGH     |
| SHORT  | STABLE | UNLIKELY | HIGH     |
| SHORT  | STABLE | POSSIBLE | HIGH     |
| SHORT  | STABLE | LIKELY   | CRITICAL |
| SHORT  | RISING | UNLIKELY | CRITICAL |
| SHORT  | RISING | POSSIBLE | CRITICAL |
| SHORT  | RISING | LIKELY   | CRITICAL |
| TIGHT  | FALLING| UNLIKELY | LOW      |
| TIGHT  | FALLING| POSSIBLE | LOW      |
| TIGHT  | FALLING| LIKELY   | MEDIUM   |
| TIGHT  | STABLE | UNLIKELY | MEDIUM   |
| TIGHT  | STABLE | POSSIBLE | MEDIUM   |
| TIGHT  | STABLE | LIKELY   | HIGH     |
| TIGHT  | RISING | UNLIKELY | HIGH     |
| TIGHT  | RISING | POSSIBLE | HIGH     |
| TIGHT  | RISING | LIKELY   | CRITICAL |
| SAFE   | FALLING| UNLIKELY | LOW      |
| SAFE   | FALLING| POSSIBLE | LOW      |
| SAFE   | FALLING| LIKELY   | LOW      |
| SAFE   | STABLE | UNLIKELY | LOW      |
| SAFE   | STABLE | POSSIBLE | LOW      |
| SAFE   | STABLE | LIKELY   | MEDIUM   |
| SAFE   | RISING | UNLIKELY | MEDIUM   |
| SAFE   | RISING | POSSIBLE | MEDIUM   |
| SAFE   | RISING | LIKELY   | HIGH     |

The base risk level is SHORT=HIGH, TIGHT=MEDIUM, SAFE=LOW. RISING and LIKELY
each raise one level; FALLING lowers one level; the result is clamped to
LOW..CRITICAL. The Hybrid engine adds ml_risk: HIGH raises one level and LOW
lowers one level. Its 81 rules are these 27 base rules crossed with the three
ml_risk terms.
"""

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import skfuzzy as fuzz

from src.config import PROJECT_ROOT, load_config


LOGGER = logging.getLogger(__name__)

BUFFER_TERMS = ("SHORT", "TIGHT", "SAFE")
TREND_TERMS = ("FALLING", "STABLE", "RISING")
SUPPLIER_TERMS = ("UNLIKELY", "POSSIBLE", "LIKELY")
ML_TERMS = ("LOW", "MEDIUM", "HIGH")
RISK_TERMS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")
RISK_LEVEL = {label: index for index, label in enumerate(RISK_TERMS)}
BASE_LEVEL = {"SHORT": "HIGH", "TIGHT": "MEDIUM", "SAFE": "LOW"}
TREND_CHANGE = {"FALLING": -1, "STABLE": 0, "RISING": 1}
SUPPLIER_CHANGE = {"UNLIKELY": 0, "POSSIBLE": 0, "LIKELY": 1}
ML_CHANGE = {"LOW": -1, "MEDIUM": 0, "HIGH": 1}
DATACO_MODES = ("Standard Class", "Same Day", "Second Class", "First Class")
MEMBERSHIP_DEFINITIONS = {
    "buffer_days": {
        "SHORT": ("trapezoid", [-10, -10, -2, 1]),
        "TIGHT": ("triangle", [-1, 3, 7]),
        "SAFE": ("trapezoid", [5, 10, 30, 30]),
    },
    "demand_trend": {
        "FALLING": ("trapezoid", [0, 0, 0.65, 0.95]),
        "STABLE": ("triangle", [0.65, 1.0, 1.35]),
        "RISING": ("trapezoid", [1.1, 1.6, 3, 3]),
    },
    "supplier_delay": {
        "UNLIKELY": ("trapezoid", [0, 0, 0.2, 0.45]),
        "POSSIBLE": ("triangle", [0.25, 0.5, 0.75]),
        "LIKELY": ("trapezoid", [0.55, 0.8, 1, 1]),
    },
    "ml_risk": {
        "LOW": ("trapezoid", [0, 0, 0.2, 0.4]),
        "MEDIUM": ("triangle", [0.3, 0.5, 0.7]),
        "HIGH": ("trapezoid", [0.6, 0.8, 1, 1]),
    },
    "risk": {
        "LOW": ("trapezoid", [0, 0, 15, 35]),
        "MEDIUM": ("triangle", [20, 42, 62]),
        "HIGH": ("triangle", [50, 68, 84]),
        "CRITICAL": ("trapezoid", [72, 88, 100, 100]),
    },
}


def _membership_sets(
    universe: np.ndarray,
    definitions: dict[str, tuple[str, list[float]]],
) -> dict[str, np.ndarray]:
    memberships = {}
    for label, (shape, points) in definitions.items():
        memberships[label] = (
            fuzz.trimf(universe, points)
            if shape == "triangle"
            else fuzz.trapmf(universe, points)
        )
    return memberships


def _consequent_level(
    buffer_term: str,
    trend_term: str,
    supplier_term: str,
    ml_term: str | None = None,
) -> str:
    level = (
        RISK_LEVEL[BASE_LEVEL[buffer_term]]
        + TREND_CHANGE[trend_term]
        + SUPPLIER_CHANGE[supplier_term]
    )
    if ml_term is not None:
        level += ML_CHANGE[ml_term]
    level = int(np.clip(level, 0, len(RISK_TERMS) - 1))
    return RISK_TERMS[level]


@lru_cache(maxsize=1)
def _build_fuzzy_system() -> dict[str, Any]:
    """Build cached input/output memberships and the explicit 27 base rules."""
    universes = {
        "buffer_days": np.arange(-10, 30.1, 0.1),
        "demand_trend": np.arange(0, 3.01, 0.01),
        "supplier_delay": np.arange(0, 1.01, 0.01),
        "ml_risk": np.arange(0, 1.001, 0.001),
        "risk": np.arange(0, 101, 1),
    }
    memberships = {
        variable: _membership_sets(
            universes[variable],
            MEMBERSHIP_DEFINITIONS[variable],
        )
        for variable in MEMBERSHIP_DEFINITIONS
    }
    rule_specs = tuple(
        (
            buffer_term,
            trend_term,
            supplier_term,
            _consequent_level(buffer_term, trend_term, supplier_term),
        )
        for buffer_term in BUFFER_TERMS
        for trend_term in TREND_TERMS
        for supplier_term in SUPPLIER_TERMS
    )
    return {
        "universes": universes,
        "memberships": memberships,
        "rule_specs": rule_specs,
    }


def model_spec() -> dict[str, Any]:
    """Return a serializable specification of memberships and base/Hybrid rules."""
    definition = _build_fuzzy_system()
    rules = []
    for buffer_term, trend_term, supplier_term, risk_term in definition["rule_specs"]:
        for ml_term in ML_TERMS:
            rules.append({
                "buffer_days": buffer_term,
                "demand_trend": trend_term,
                "supplier_delay": supplier_term,
                "ml_risk": ml_term,
                "base_risk": risk_term,
                "hybrid_risk": _consequent_level(
                    buffer_term,
                    trend_term,
                    supplier_term,
                    ml_term,
                ),
            })
    return {
        "membership_functions": {
            variable: {
                label: {"shape": shape, "points": list(points)}
                for label, (shape, points) in memberships.items()
            }
            for variable, memberships in MEMBERSHIP_DEFINITIONS.items()
        },
        "base_rules": [
            {
                "buffer_days": buffer,
                "demand_trend": trend,
                "supplier_delay": supplier,
                "risk": risk,
            }
            for buffer, trend, supplier, risk in definition["rule_specs"]
        ],
        "hybrid_rules": rules,
        "defuzzification": "centroid",
        "risk_label_thresholds": [30, 55, 75],
    }


def normalize_supplier_delay(
    delay_rates: Any,
    shipping_data: pd.DataFrame,
) -> np.ndarray:
    """Scale per-mode late rates to [0, 1] using the four DataCo mode extrema."""
    mode_rates = (
        shipping_data.groupby("Shipping Mode", observed=True)["Late_delivery_risk"]
        .mean()
        .reindex(DATACO_MODES)
    )
    if mode_rates.isna().any():
        missing = mode_rates.index[mode_rates.isna()].tolist()
        raise ValueError(f"DataCo delay rates missing for shipping modes: {missing}")
    minimum = float(mode_rates.min())
    maximum = float(mode_rates.max())
    values = np.asarray(delay_rates, dtype=np.float64)
    if maximum == minimum:
        return np.zeros_like(values)
    return np.clip((values - minimum) / (maximum - minimum), 0.0, 1.0)


def build_fuzzy_inputs(
    features: pd.DataFrame,
    ml_risk: Any,
    shipping_data: pd.DataFrame,
) -> pd.DataFrame:
    """Derive clipped buffer, trend, normalized supplier, and ML fuzzy inputs."""
    rolling_28 = features["rolling_demand_mean_28"].to_numpy(dtype=np.float64)
    rolling_7 = features["rolling_demand_mean_7"].to_numpy(dtype=np.float64)
    buffer = (
        features["inventory_position"].to_numpy(dtype=np.float64)
        / np.maximum(rolling_28, 0.05)
        - features["lead_time_mean"].to_numpy(dtype=np.float64)
    )
    trend = np.divide(
        rolling_7,
        rolling_28,
        out=np.ones_like(rolling_7),
        where=rolling_28 > 0,
    )
    ml_values = np.asarray(ml_risk, dtype=np.float64)
    if ml_values.ndim == 0:
        ml_values = np.full(len(features), float(ml_values), dtype=np.float64)
    if len(ml_values) != len(features):
        raise ValueError("ml_risk must contain one probability per feature row")
    return pd.DataFrame(
        {
            "buffer_days": np.clip(buffer, -10.0, 30.0),
            "demand_trend": np.clip(trend, 0.0, 3.0),
            "supplier_delay": normalize_supplier_delay(
                features["supplier_delay_risk"].to_numpy(),
                shipping_data,
            ),
            "ml_risk": np.clip(ml_values, 0.0, 1.0),
        },
        index=features.index,
    )


def _labels(risk_scores: np.ndarray) -> np.ndarray:
    return np.select(
        [
            risk_scores < 30,
            risk_scores < 55,
            risk_scores < 75,
        ],
        ["LOW", "MEDIUM", "HIGH"],
        default="CRITICAL",
    )


def _score_arrays(
    buffer_days: Any,
    demand_trend: Any,
    supplier_delay: Any,
    ml_risk: Any | None,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    arrays = [
        np.asarray(buffer_days, dtype=np.float64),
        np.asarray(demand_trend, dtype=np.float64),
        np.asarray(supplier_delay, dtype=np.float64),
    ]
    if ml_risk is not None:
        arrays.append(np.asarray(ml_risk, dtype=np.float64))
    broadcast = np.broadcast_arrays(*arrays)
    original_shape = broadcast[0].shape
    buffers = np.clip(broadcast[0].ravel(), -10.0, 30.0)
    trends = np.clip(broadcast[1].ravel(), 0.0, 3.0)
    suppliers = np.clip(broadcast[2].ravel(), 0.0, 1.0)
    ml_values = (
        np.clip(broadcast[3].ravel(), 0.0, 1.0)
        if ml_risk is not None
        else None
    )
    all_values = [buffers, trends, suppliers]
    if ml_values is not None:
        all_values.append(ml_values)
    if not all(np.isfinite(values).all() for values in all_values):
        raise ValueError("Fuzzy inputs must be finite values")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")

    definition = _build_fuzzy_system()
    universes = definition["universes"]
    memberships = definition["memberships"]
    risk_universe = universes["risk"]
    risk_memberships = memberships["risk"]
    scores = np.empty(buffers.size, dtype=np.float32)
    for start in range(0, buffers.size, chunk_size):
        end = min(start + chunk_size, buffers.size)
        buffer_chunk = buffers[start:end]
        trend_chunk = trends[start:end]
        supplier_chunk = suppliers[start:end]
        row_count = end - start

        degrees = {
            "buffer_days": {
                label: np.interp(
                    buffer_chunk,
                    universes["buffer_days"],
                    membership,
                )
                for label, membership in memberships["buffer_days"].items()
            },
            "demand_trend": {
                label: np.interp(
                    trend_chunk,
                    universes["demand_trend"],
                    membership,
                )
                for label, membership in memberships["demand_trend"].items()
            },
            "supplier_delay": {
                label: np.interp(
                    supplier_chunk,
                    universes["supplier_delay"],
                    membership,
                )
                for label, membership in memberships["supplier_delay"].items()
            },
        }
        ml_degrees = None
        if ml_values is not None:
            ml_chunk = ml_values[start:end]
            ml_degrees = {
                label: np.interp(
                    ml_chunk,
                    universes["ml_risk"],
                    membership,
                )
                for label, membership in memberships["ml_risk"].items()
            }

        activations = {
            label: np.zeros(row_count, dtype=np.float64)
            for label in RISK_TERMS
        }
        for buffer_term, trend_term, supplier_term, risk_term in definition["rule_specs"]:
            activation = np.minimum.reduce([
                degrees["buffer_days"][buffer_term],
                degrees["demand_trend"][trend_term],
                degrees["supplier_delay"][supplier_term],
            ])
            if ml_degrees is None:
                np.maximum(
                    activations[risk_term],
                    activation,
                    out=activations[risk_term],
                )
            else:
                for ml_term in ML_TERMS:
                    hybrid_risk = _consequent_level(
                        buffer_term,
                        trend_term,
                        supplier_term,
                        ml_term,
                    )
                    hybrid_activation = np.minimum(
                        activation,
                        ml_degrees[ml_term],
                    )
                    np.maximum(
                        activations[hybrid_risk],
                        hybrid_activation,
                        out=activations[hybrid_risk],
                    )

        aggregate = np.zeros((row_count, len(risk_universe)), dtype=np.float64)
        for label in RISK_TERMS:
            implied = np.minimum(
                activations[label][:, np.newaxis],
                risk_memberships[label][np.newaxis, :],
            )
            np.maximum(aggregate, implied, out=aggregate)
        denominator = aggregate.sum(axis=1)
        centroid = np.divide(
            aggregate @ risk_universe,
            denominator,
            out=np.full(row_count, 50.0, dtype=np.float64),
            where=denominator > 0,
        )
        scores[start:end] = np.clip(centroid, 0.0, 100.0)

    score_values = scores.reshape(original_shape)
    return score_values, _labels(score_values)


def score_many(
    buffer_days: Any,
    demand_trend: Any,
    supplier_delay: Any,
    chunk_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Mamdani scores and labels for the base 27-rule engine."""
    return _score_arrays(
        buffer_days,
        demand_trend,
        supplier_delay,
        None,
        chunk_size,
    )


def score_many_hybrid(
    buffer_days: Any,
    demand_trend: Any,
    supplier_delay: Any,
    ml_risk: Any,
    chunk_size: int = 10000,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Mamdani scores and labels for the Hybrid 81-rule engine."""
    return _score_arrays(
        buffer_days,
        demand_trend,
        supplier_delay,
        ml_risk,
        chunk_size,
    )


def score(
    buffer_days: float,
    demand_trend: float,
    supplier_delay: float,
) -> tuple[float, str]:
    values, labels = score_many(buffer_days, demand_trend, supplier_delay)
    return float(np.asarray(values).item()), str(np.asarray(labels).item())


def score_hybrid(
    buffer_days: float,
    demand_trend: float,
    supplier_delay: float,
    ml_risk: float,
) -> tuple[float, str]:
    values, labels = score_many_hybrid(
        buffer_days,
        demand_trend,
        supplier_delay,
        ml_risk,
    )
    return float(np.asarray(values).item()), str(np.asarray(labels).item())


def score_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Score both fuzzy engines from their named input columns."""
    fuzzy_score, fuzzy_label = score_many(
        frame["buffer_days"].to_numpy(),
        frame["demand_trend"].to_numpy(),
        frame["supplier_delay"].to_numpy(),
    )
    hybrid_score, hybrid_label = score_many_hybrid(
        frame["buffer_days"].to_numpy(),
        frame["demand_trend"].to_numpy(),
        frame["supplier_delay"].to_numpy(),
        frame["ml_risk"].to_numpy(),
    )
    return pd.DataFrame(
        {
            "risk_score": fuzzy_score,
            "risk_label": fuzzy_label,
            "hybrid_score": hybrid_score,
            "hybrid_label": hybrid_label,
        },
        index=frame.index,
    )


def save_membership_plots(output_dir: Path | None = None) -> list[Path]:
    """Save membership function plots for all fuzzy variables."""
    definition = _build_fuzzy_system()
    directory = (
        output_dir
        if output_dir is not None
        else PROJECT_ROOT / load_config()["paths"]["outputs"] / "figures"
    )
    directory.mkdir(parents=True, exist_ok=True)
    variables = [
        ("buffer_days", BUFFER_TERMS),
        ("demand_trend", TREND_TERMS),
        ("supplier_delay", SUPPLIER_TERMS),
        ("ml_risk", ML_TERMS),
        ("risk", RISK_TERMS),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(12, 12))
    for ax, (variable, terms) in zip(axes.flat, variables):
        for label in terms:
            ax.plot(
                definition["universes"][variable],
                definition["memberships"][variable][label],
                label=label,
            )
        ax.set(
            title=variable.replace("_", " ").title(),
            xlabel=variable,
            ylabel="Membership",
        )
        ax.legend()
    axes.flat[-1].set_visible(False)
    fig.tight_layout()
    path = directory / "fuzzy_membership_functions.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [path]


if __name__ == "__main__":
    save_membership_plots()
    LOGGER.info(
        "Initialized fuzzy engines with %d base rules and %d Hybrid rules",
        len(_build_fuzzy_system()["rule_specs"]),
        len(_build_fuzzy_system()["rule_specs"]) * len(ML_TERMS),
    )
