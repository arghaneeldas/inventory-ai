"""Classical reorder-point and economic-order-quantity policy."""

import logging
import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.config import PROJECT_ROOT, load_config
from src.lead_time import (
    assign_shipping_mode,
    load_shipping_data,
    shipping_mode_frequencies,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)


def reorder_point(
    d_bar: float,
    lead_time: float,
    safety_stock: float,
) -> float:
    """Calculate reorder point: mean lead-time demand plus safety stock."""
    return float(d_bar * lead_time + safety_stock)


def safety_stock(
    d_bar: float,
    sigma_d: float,
    lead_time: float,
    sigma_lead_time: float,
    z_value: float,
) -> float:
    """Include both demand and lead-time variability in safety stock."""
    variance = lead_time * sigma_d**2 + d_bar**2 * sigma_lead_time**2
    return float(z_value * np.sqrt(max(variance, 0.0)))


def economic_order_quantity(
    d_bar: float,
    mean_price: float,
    order_cost: float,
    holding_rate_annual: float,
) -> int:
    """Calculate annual-demand EOQ, with a minimum quantity of one."""
    holding_cost = holding_rate_annual * mean_price
    if holding_cost <= 0:
        return 1
    annual_demand = d_bar * 365.0
    return max(1, math.ceil(math.sqrt(
        2.0 * annual_demand * order_cost / holding_cost
    )))


def capped_order_quantity(
    eoq: float,
    d_bar: float,
    max_days_supply: int,
) -> int:
    """Cap EOQ by shelf-life supply while retaining a one-unit minimum."""
    supply = max(0.0, d_bar) * max_days_supply
    supply_cap = math.ceil(np.nextafter(supply, -math.inf))
    return max(1, min(math.ceil(max(0.0, eoq)), supply_cap))


def calculate_classical_policy(
    demand_df: pd.DataFrame,
    config: dict | None = None,
    as_of_day: int | None = None,
    mode_frequencies: pd.Series | None = None,
) -> pd.DataFrame:
    """Calculate per-item ROP and EOQ from a fixed trailing lookback."""
    project_config = config or load_config()
    inventory = project_config["inventory"]
    if as_of_day is None:
        as_of_day = int(project_config["split"]["train_end"])
    lookback_days = int(inventory["lookback_days"])
    lookback_start = int(as_of_day) - lookback_days + 1
    target_service = float(inventory["target_service_level"])
    z_value = float(norm.ppf(target_service))
    frequencies = (
        mode_frequencies
        if mode_frequencies is not None
        else shipping_mode_frequencies(project_config)
    )

    training = demand_df.loc[
        demand_df["d_num"].between(lookback_start, int(as_of_day))
    ]
    required_columns = {"id", "d_num", "sales", "sell_price"}
    missing = required_columns.difference(training.columns)
    if missing:
        raise ValueError(f"Missing demand columns: {sorted(missing)}")
    if training.empty:
        raise ValueError("No training-period demand rows are available")

    demand_stats = (
        training.groupby("id", observed=True)
        .agg(
            d_bar=("sales", "mean"),
            sigma_d=("sales", "std"),
            mean_price=("sell_price", "mean"),
        )
        .reset_index()
    )
    all_items = demand_df[["id"]].drop_duplicates()
    demand_stats = all_items.merge(demand_stats, on="id", how="left")
    cold_start_count = int(demand_stats["d_bar"].isna().sum())
    fallback_price = float(training["sell_price"].mean())
    demand_stats["d_bar"] = demand_stats["d_bar"].fillna(0.0)
    demand_stats["sigma_d"] = demand_stats["sigma_d"].fillna(0.0)
    demand_stats["mean_price"] = demand_stats["mean_price"].fillna(fallback_price)
    if "item_id" in demand_df.columns:
        item_names = demand_df[["id", "item_id"]].drop_duplicates("id").set_index("id")[
            "item_id"
        ]
    else:
        item_names = pd.Series(demand_stats["id"].astype(str).to_numpy(), index=demand_stats["id"])
    demand_stats["shipping_mode"] = demand_stats["id"].map(
        lambda item_id: assign_shipping_mode(
            str(item_names.get(item_id, item_id)),
            frequencies,
        )
    )

    shipping_data = load_shipping_data(project_config)
    lead_stats = shipping_data.groupby("Shipping Mode", observed=True).agg(
        mean_lead_time=("Days for shipping (real)", "mean"),
        sigma_lead_time=("Days for shipping (real)", "std"),
        supplier_delay_risk=("Late_delivery_risk", "mean"),
    )
    demand_stats["L"] = (
        demand_stats["shipping_mode"]
        .map(lead_stats["mean_lead_time"])
        .clip(lower=1.0)
    )
    demand_stats["sigma_L"] = (
        demand_stats["shipping_mode"]
        .map(lead_stats["sigma_lead_time"])
        .fillna(0.0)
    )
    demand_stats["supplier_delay_risk"] = demand_stats["shipping_mode"].map(
        lead_stats["supplier_delay_risk"]
    )
    demand_stats["SS"] = [
        safety_stock(
            float(row.d_bar),
            float(row.sigma_d),
            float(row.L),
            float(row.sigma_L),
            z_value,
        )
        for row in demand_stats.itertuples(index=False)
    ]
    demand_stats["ROP"] = demand_stats.apply(
        lambda row: reorder_point(row["d_bar"], row["L"], row["SS"]),
        axis=1,
    )

    demand_stats["EOQ"] = [
        economic_order_quantity(
            float(row.d_bar),
            float(row.mean_price),
            float(inventory["order_cost"]),
            float(inventory["holding_rate_annual"]),
        )
        for row in demand_stats.itertuples(index=False)
    ]
    demand_stats["Q"] = [
        capped_order_quantity(
            float(row.EOQ),
            float(row.d_bar),
            int(inventory["max_days_supply"]),
        )
        for row in demand_stats.itertuples(index=False)
    ]

    policy = demand_stats[
        [
            "id",
            "d_bar",
            "sigma_d",
            "L",
            "sigma_L",
            "supplier_delay_risk",
            "SS",
            "ROP",
            "EOQ",
            "Q",
        ]
    ].copy()
    for column in (
        "d_bar",
        "sigma_d",
        "L",
        "sigma_L",
        "supplier_delay_risk",
        "SS",
        "ROP",
    ):
        policy[column] = policy[column].astype("float32")
    LOGGER.info("Calculated classical policies for %d items", len(policy))
    LOGGER.info(
        "As-of day=%d; lookback=d_%d..d_%d; service z=%.4f; cold-start items=%d; "
        "average ROP=%.2f; average EOQ=%.2f; average Q=%.2f",
        as_of_day,
        lookback_start,
        as_of_day,
        z_value,
        cold_start_count,
        policy["ROP"].mean(),
        policy["EOQ"].mean(),
        policy["Q"].mean(),
    )
    return policy


def run_classical_policy(config: dict | None = None) -> pd.DataFrame:
    """Load M5 demand, calculate policy, and persist the policy table."""
    project_config = config or load_config()
    data_path = PROJECT_ROOT / project_config["paths"]["processed"] / "m5_sample.parquet"
    demand = pd.read_parquet(data_path)
    policy = calculate_classical_policy(demand, project_config)

    table_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    output_path = table_dir / "classical_policy.csv"
    policy.to_csv(output_path, index=False)
    LOGGER.info("Saved classical policy to %s", output_path)
    return policy


def main() -> None:
    """Run classical policy calculation."""
    run_classical_policy()


if __name__ == "__main__":
    main()
