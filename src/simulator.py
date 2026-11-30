"""Daily continuous-review inventory simulation."""

import heapq
import logging

import numpy as np
import pandas as pd

from src.classical_policy import calculate_classical_policy
from src.config import PROJECT_ROOT, load_config
from src.lead_time import assign_shipping_mode, sample_lead_time, shipping_mode_frequencies


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)


def _summary_by_item(daily_log: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily simulation rows into per-item inventory metrics."""
    grouped = daily_log.groupby("id", observed=True)
    summary = grouped.agg(
        demand=("demand", "sum"),
        served=("served", "sum"),
        stockout_days=("stockout", "sum"),
        average_on_hand=("on_hand", "mean"),
        holding_cost=("holding_cost", "sum"),
        ordering_cost=("ordering_cost", "sum"),
        stockout_penalty_cost=("stockout_penalty_cost", "sum"),
    ).reset_index()
    summary["fill_rate"] = np.divide(
        summary["served"],
        summary["demand"],
        out=np.ones(len(summary), dtype=np.float64),
        where=summary["demand"].to_numpy() > 0,
    )
    summary["total_cost"] = (
        summary["holding_cost"]
        + summary["ordering_cost"]
        + summary["stockout_penalty_cost"]
    )

    total_demand = float(summary["demand"].sum())
    total_served = float(summary["served"].sum())
    total = pd.DataFrame([{
        "id": "TOTAL",
        "demand": total_demand,
        "served": total_served,
        "stockout_days": int(summary["stockout_days"].sum()),
        "average_on_hand": float(daily_log["on_hand"].mean()),
        "holding_cost": float(summary["holding_cost"].sum()),
        "ordering_cost": float(summary["ordering_cost"].sum()),
        "stockout_penalty_cost": float(summary["stockout_penalty_cost"].sum()),
        "fill_rate": total_served / total_demand if total_demand else 1.0,
        "total_cost": float(summary["total_cost"].sum()),
    }])
    return pd.concat([summary, total], ignore_index=True)


def simulate(
    policy_df: pd.DataFrame,
    demand_df: pd.DataFrame,
    window: tuple[int, int],
    rng: np.random.Generator,
    lead_time_multiplier: float = 1.0,
    demand_spike_pct: float = 0.0,
    extra_supplier_delay_days: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate daily inventory and return daily logs and cost summary.

    The demand window is inclusive. Optional what-if inputs scale sampled lead
    times, demand, or add a fixed supplier delay.
    """
    start_day, end_day = map(int, window)
    if start_day > end_day:
        raise ValueError("window start must be <= window end")
    if lead_time_multiplier <= 0:
        raise ValueError("lead_time_multiplier must be positive")
    if demand_spike_pct < -100:
        raise ValueError("demand_spike_pct cannot be below -100")

    required_policy = {"id", "d_bar", "L", "ROP", "EOQ"}
    required_demand = {"id", "d_num", "sales", "sell_price"}
    if not required_policy.issubset(policy_df.columns):
        raise ValueError(f"policy_df missing {sorted(required_policy - set(policy_df.columns))}")
    if not required_demand.issubset(demand_df.columns):
        raise ValueError(f"demand_df missing {sorted(required_demand - set(demand_df.columns))}")

    policy = policy_df.set_index("id")
    window_data = demand_df.loc[
        demand_df["d_num"].between(start_day, end_day)
    ].copy()
    if window_data.empty:
        raise ValueError(f"No demand rows found in simulation window {window}")

    config = load_config()
    inventory_config = config["inventory"]
    mode_frequencies = shipping_mode_frequencies(config)
    output_rows: list[dict] = []

    for item_id, item_demand in window_data.groupby("id", observed=True, sort=False):
        if item_id not in policy.index:
            LOGGER.warning("Skipping demand for item without policy: %s", item_id)
            continue
        item_policy = policy.loc[item_id]
        reorder_point = max(0.0, float(item_policy["ROP"]))
        order_quantity = max(1, int(np.ceil(float(item_policy["EOQ"]))))
        mean_demand = max(float(item_policy["d_bar"]), 0.0)
        mode = assign_shipping_mode(str(item_id), mode_frequencies)

        on_hand = reorder_point + order_quantity
        pipeline: list[tuple[int, int]] = []
        holding_rate = float(inventory_config["holding_rate_annual"])
        order_cost = float(inventory_config["order_cost"])
        stockout_margin = float(inventory_config["stockout_penalty_margin"])

        for day, daily_rows in item_demand.groupby("d_num", observed=True, sort=True):
            arrivals = 0
            while pipeline and pipeline[0][0] <= int(day):
                _, quantity = heapq.heappop(pipeline)
                on_hand += quantity
                arrivals += quantity

            row = daily_rows.iloc[0]
            price = max(float(row["sell_price"]), 0.0)
            demand = max(float(row["sales"]), 0.0) * (1.0 + demand_spike_pct / 100.0)
            served = min(on_hand, demand)
            lost_sales = max(0.0, demand - served)
            on_hand -= served

            inventory_position = on_hand + sum(quantity for _, quantity in pipeline)
            ordered_quantity = 0
            ordering_cost = 0.0
            if inventory_position <= reorder_point:
                lead_time = sample_lead_time(rng, mode=mode)
                lead_time = max(
                    1,
                    int(np.ceil(lead_time * lead_time_multiplier))
                    + int(extra_supplier_delay_days),
                )
                heapq.heappush(
                    pipeline,
                    (int(day) + lead_time, order_quantity),
                )
                ordered_quantity = order_quantity
                ordering_cost = order_cost
                inventory_position += order_quantity

            holding_cost = on_hand * price * holding_rate / 365.0
            penalty_cost = lost_sales * price * stockout_margin
            forecast_mean = float(row.get("forecast_mean", mean_demand))
            days_of_cover = on_hand / forecast_mean if forecast_mean > 0 else np.inf
            output_rows.append({
                "id": item_id,
                "d_num": int(day),
                "demand": demand,
                "served": served,
                "lost_sales": lost_sales,
                "stockout": int(lost_sales > 0),
                "on_hand": on_hand,
                "inventory_position": inventory_position,
                "arrivals": arrivals,
                "order_qty": ordered_quantity,
                "lead_time": lead_time if ordered_quantity else np.nan,
                "shipping_mode": mode,
                "days_of_cover": days_of_cover,
                "holding_cost": holding_cost,
                "ordering_cost": ordering_cost,
                "stockout_penalty_cost": penalty_cost,
                "total_cost": holding_cost + ordering_cost + penalty_cost,
            })

    daily_log = pd.DataFrame(output_rows)
    if daily_log.empty:
        raise ValueError("No item rows could be simulated with the supplied policies")
    summary = _summary_by_item(daily_log)
    return daily_log, summary


def run_classical_simulation(
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the classical policy and simulate the configured policy_eval window."""
    project_config = config or load_config()
    data_path = PROJECT_ROOT / project_config["paths"]["processed"] / "m5_sample.parquet"
    demand = pd.read_parquet(data_path)
    policy = calculate_classical_policy(demand, project_config)

    start_day, end_day = project_config["split"]["policy_eval"]
    rng = np.random.default_rng(int(project_config["seed"]))
    daily_log, summary = simulate(
        policy,
        demand,
        (int(start_day), int(end_day)),
        rng,
    )

    output_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    table_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    daily_log.to_parquet(output_dir / "classical_simulation_daily.parquet", index=False)
    summary.to_csv(table_dir / "classical_simulation_summary.csv", index=False)
    LOGGER.info(
        "Simulation window d_%d-d_%d; daily rows=%d",
        start_day,
        end_day,
        len(daily_log),
    )
    LOGGER.info("Simulation summary:\n%s", summary.tail(1).to_string(index=False))
    LOGGER.info(
        "Saved daily log and summary to %s and %s",
        output_dir / "classical_simulation_daily.parquet",
        table_dir / "classical_simulation_summary.csv",
    )
    return daily_log, summary


def main() -> None:
    """Run the classical policy simulation on policy_eval."""
    run_classical_simulation()


if __name__ == "__main__":
    main()
