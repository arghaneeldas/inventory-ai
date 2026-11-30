"""Empirical DataCo lead-time distributions and deterministic item assignments."""

import hashlib
import logging
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _read_shipping_data(csv_path: str) -> pd.DataFrame:
    """Load only the DataCo columns needed for lead-time simulation."""
    data = pd.read_csv(
        csv_path,
        encoding="latin-1",
        usecols=[
            "Days for shipping (real)",
            "Late_delivery_risk",
            "Shipping Mode",
        ],
    )
    data = data.dropna(subset=["Days for shipping (real)", "Shipping Mode"])
    data["Days for shipping (real)"] = pd.to_numeric(
        data["Days for shipping (real)"], errors="coerce"
    )
    data["Late_delivery_risk"] = pd.to_numeric(
        data["Late_delivery_risk"], errors="coerce"
    )
    return data.dropna(subset=["Days for shipping (real)", "Late_delivery_risk"])


def load_shipping_data(config: dict | None = None) -> pd.DataFrame:
    """Return cached cleaned DataCo shipping observations."""
    project_config = config or load_config()
    path = (
        PROJECT_ROOT
        / project_config["paths"]["raw_dataco"]
        / "DataCoSupplyChainDataset.csv"
    )
    return _read_shipping_data(str(path.resolve()))


def shipping_mode_frequencies(config: dict | None = None) -> pd.Series:
    """Return DataCo shipping-mode frequencies in descending order."""
    data = load_shipping_data(config)
    return data["Shipping Mode"].value_counts(normalize=True).sort_index()


def assign_shipping_mode(
    item_id: str,
    mode_frequencies: pd.Series | None = None,
) -> str:
    """Assign a DataCo shipping mode deterministically using SHA-256."""
    frequencies = mode_frequencies
    if frequencies is None:
        frequencies = shipping_mode_frequencies()
    frequencies = frequencies[frequencies > 0].sort_index()
    if frequencies.empty:
        raise ValueError("No non-empty DataCo shipping-mode frequencies available")

    cumulative = frequencies.cumsum().to_numpy()
    digest = hashlib.sha256(str(item_id).encode("utf-8")).digest()
    fraction = int.from_bytes(digest[:8], byteorder="big") / 2**64
    index = min(int(np.searchsorted(cumulative, fraction, side="right")), len(frequencies) - 1)
    return str(frequencies.index[index])


def sample_lead_time(rng: np.random.Generator, mode: str | None = None) -> int:
    """Sample an empirical lead time, with a minimum of one day."""
    data = load_shipping_data()
    if mode is not None:
        values = data.loc[
            data["Shipping Mode"] == mode, "Days for shipping (real)"
        ].to_numpy(dtype=np.int32)
        if values.size == 0:
            raise ValueError(f"No DataCo lead-time observations for mode {mode!r}")
    else:
        values = data["Days for shipping (real)"].to_numpy(dtype=np.int32)
    return max(1, int(rng.choice(values)))


def build_lead_time_stats(config: dict | None = None) -> pd.DataFrame:
    """Calculate overall/by-mode lead-time and supplier-delay summaries."""
    project_config = config or load_config()
    data = load_shipping_data(project_config)

    overall = pd.DataFrame([{
        "shipping_mode": "Overall",
        "count": len(data),
        "frequency": 1.0,
        "mean_lead_time": data["Days for shipping (real)"].mean(),
        "std_lead_time": data["Days for shipping (real)"].std(),
        "supplier_delay_risk": data["Late_delivery_risk"].mean(),
    }])
    by_mode = (
        data.groupby("Shipping Mode", observed=True)
        .agg(
            count=("Days for shipping (real)", "size"),
            mean_lead_time=("Days for shipping (real)", "mean"),
            std_lead_time=("Days for shipping (real)", "std"),
            supplier_delay_risk=("Late_delivery_risk", "mean"),
        )
        .rename_axis("shipping_mode")
        .reset_index()
    )
    by_mode["frequency"] = by_mode["count"] / by_mode["count"].sum()
    stats = pd.concat([overall, by_mode], ignore_index=True)

    output_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "lead_time_stats.csv"
    stats.to_csv(output_path, index=False)
    LOGGER.info(
        "DataCo shipping observations: %d; modes: %d",
        len(data),
        len(by_mode),
    )
    LOGGER.info("Saved lead-time statistics to %s", output_path)
    LOGGER.info("Lead-time statistics:\n%s", stats.to_string(index=False))
    return stats


def main() -> None:
    """Run lead-time analysis as a standalone module."""
    build_lead_time_stats()


if __name__ == "__main__":
    main()
