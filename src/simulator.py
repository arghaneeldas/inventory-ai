"""Vectorized daily continuous-review inventory simulation."""

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.classical_policy import calculate_classical_policy
from src.config import PROJECT_ROOT, load_config
from src.lead_time import assign_shipping_mode, load_shipping_data


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)
LEAD_TIME_SAMPLES_PER_ITEM = 256
WARMUP_DAYS = 28
_TOTALS_RUNTIME_LOGGED = False


@dataclass(frozen=True)
class SimContext:
    """Prepared matrices and sampled lead times shared across policy evaluations."""

    item_ids: np.ndarray
    demand_matrix: np.ndarray
    price_matrix: np.ndarray
    lead_samples: np.ndarray
    simulation_days: np.ndarray
    start_day: int
    end_day: int
    warmup_count: int
    holding_rate: float
    order_cost: float
    stockout_margin: float
    seeds: tuple[int, ...]


def prepare_sim_context(
    demand_df: pd.DataFrame,
    window: tuple[int, int],
    seeds: list[int] | tuple[int, ...],
    config: dict | None = None,
) -> SimContext:
    """Prepare demand, prices, shipping modes, and per-seed lead-time samples once."""
    started = time.perf_counter()
    start_day, end_day = map(int, window)
    if start_day > end_day:
        raise ValueError("window start must be <= window end")
    seed_values = tuple(int(seed) for seed in seeds)
    if not seed_values or len(set(seed_values)) != len(seed_values):
        raise ValueError("seeds must be a non-empty sequence of unique integers")

    required = {"id", "d_num", "sales", "sell_price"}
    missing = required.difference(demand_df.columns)
    if missing:
        raise ValueError(f"demand_df missing {sorted(missing)}")
    project_config = config or load_config()
    history_start = start_day - WARMUP_DAYS
    simulation_days = np.arange(history_start, end_day + 1, dtype=np.int32)
    day_count = len(simulation_days)
    warmup_count = start_day - history_start
    item_ids = demand_df["id"].astype(str).drop_duplicates().to_numpy(dtype=object)
    item_count = len(item_ids)
    if item_count == 0:
        raise ValueError("No items were supplied in demand_df")
    item_positions = {item_id: position for position, item_id in enumerate(item_ids)}

    demand_matrix = np.zeros((item_count, day_count), dtype=np.float32)
    price_matrix = np.full((item_count, day_count), np.nan, dtype=np.float32)
    observations = demand_df.loc[
        demand_df["d_num"].between(history_start, end_day),
        ["id", "d_num", "sales", "sell_price"],
    ].copy()
    observations["id"] = observations["id"].astype(str)
    observations["item_position"] = observations["id"].map(item_positions)
    observations = observations.dropna(subset=["item_position"])
    row_indices = observations["item_position"].to_numpy(dtype=np.int32)
    day_indices = observations["d_num"].to_numpy(dtype=np.int32) - history_start
    demand_matrix[row_indices, day_indices] = observations["sales"].to_numpy(
        dtype=np.float32
    )
    price_matrix[row_indices, day_indices] = observations["sell_price"].to_numpy(
        dtype=np.float32
    )
    for day_index in range(1, day_count):
        missing_price = np.isnan(price_matrix[:, day_index])
        price_matrix[missing_price, day_index] = price_matrix[
            missing_price, day_index - 1
        ]
    np.nan_to_num(price_matrix, copy=False, nan=0.0)

    shipping = load_shipping_data(project_config)
    mode_frequencies = shipping["Shipping Mode"].value_counts(normalize=True)
    if "item_id" in demand_df.columns:
        item_names = (
            demand_df[["id", "item_id"]]
            .drop_duplicates("id")
            .set_index("id")["item_id"]
        )
    else:
        item_names = pd.Series(item_ids, index=item_ids)
    item_modes = np.array([
        assign_shipping_mode(
            str(item_names.get(item_id, item_id)),
            mode_frequencies,
        )
        for item_id in item_ids
    ], dtype=object)
    lead_time_values = {
        mode: np.maximum(
            group["Days for shipping (real)"].to_numpy(dtype=np.int16),
            1,
        )
        for mode, group in shipping.groupby("Shipping Mode", observed=True)
    }
    missing_lead_modes = set(item_modes).difference(lead_time_values)
    if missing_lead_modes:
        raise ValueError(
            "No lead-time observations for shipping modes: "
            + ", ".join(sorted(missing_lead_modes))
        )

    lead_samples = np.empty(
        (len(seed_values), item_count, LEAD_TIME_SAMPLES_PER_ITEM),
        dtype=np.int16,
    )
    for seed_index, seed in enumerate(seed_values):
        rng = np.random.default_rng(seed)
        for mode, values in lead_time_values.items():
            mode_items = np.flatnonzero(item_modes == mode)
            if len(mode_items):
                lead_samples[seed_index, mode_items] = rng.choice(
                    values,
                    size=(len(mode_items), LEAD_TIME_SAMPLES_PER_ITEM),
                    replace=True,
                )

    inventory = project_config["inventory"]
    context = SimContext(
        item_ids=item_ids,
        demand_matrix=demand_matrix,
        price_matrix=price_matrix,
        lead_samples=lead_samples,
        simulation_days=simulation_days,
        start_day=start_day,
        end_day=end_day,
        warmup_count=warmup_count,
        holding_rate=float(inventory["holding_rate_annual"]),
        order_cost=float(inventory["order_cost"]),
        stockout_margin=float(inventory["stockout_penalty_margin"]),
        seeds=seed_values,
    )
    LOGGER.info(
        "Prepared simulation context: %d items x %d days, %d seeds in %.3f seconds",
        item_count,
        end_day - start_day + 1,
        len(seed_values),
        time.perf_counter() - started,
    )
    return context


def simulate_totals(
    context: SimContext,
    rop: np.ndarray,
    q: np.ndarray,
    seed_index: int,
) -> tuple[float, float, int, float]:
    """Run a numpy-only simulation and return cost, fill, stockout days, and inventory."""
    global _TOTALS_RUNTIME_LOGGED
    started = time.perf_counter()
    if seed_index < 0 or seed_index >= len(context.seeds):
        raise IndexError(f"seed_index out of range: {seed_index}")
    item_count = len(context.item_ids)
    reorder_point = np.asarray(rop, dtype=np.float32)
    order_quantity = np.asarray(q, dtype=np.int32)
    if reorder_point.shape != (item_count,) or order_quantity.shape != (item_count,):
        raise ValueError("rop and q must have one value per prepared item")
    reorder_point = np.maximum(reorder_point, 0.0)
    order_quantity = np.maximum(order_quantity, 1)

    lead_samples = context.lead_samples[seed_index]
    max_lead = int(lead_samples.max()) if lead_samples.size else 1
    day_count = len(context.simulation_days)
    eval_day_count = context.end_day - context.start_day + 1
    arrival_schedule = np.zeros(
        (item_count, day_count + max_lead + 1),
        dtype=np.float32,
    )
    lead_cursor = np.zeros(item_count, dtype=np.int32)
    on_hand = reorder_point + order_quantity
    pending_quantity = np.zeros(item_count, dtype=np.float32)
    total_demand = 0.0
    total_served = 0.0
    total_stockout_days = 0
    total_holding_cost = 0.0
    total_ordering_cost = 0.0
    total_penalty_cost = 0.0
    total_on_hand = 0.0

    for day_index, day in enumerate(context.simulation_days):
        arrivals = arrival_schedule[:, day_index]
        on_hand += arrivals
        pending_quantity -= arrivals
        day_demand = context.demand_matrix[:, day_index]
        served = np.minimum(on_hand, day_demand)
        lost = np.maximum(day_demand - served, 0.0)
        on_hand -= served

        inventory_position = on_hand + pending_quantity
        order_rows = np.flatnonzero(inventory_position <= reorder_point)
        ordered_quantity = np.zeros(item_count, dtype=np.float32)
        if len(order_rows):
            sample_indices = (
                lead_cursor[order_rows] % LEAD_TIME_SAMPLES_PER_ITEM
            )
            sampled_lead = lead_samples[order_rows, sample_indices]
            lead_cursor[order_rows] += 1
            order_lead = np.maximum(sampled_lead.astype(np.int32), 1)
            arrivals_on = day_index + order_lead
            arrival_schedule[order_rows, arrivals_on] += order_quantity[order_rows]
            pending_quantity[order_rows] += order_quantity[order_rows]
            ordered_quantity[order_rows] = order_quantity[order_rows]

        if day >= context.start_day:
            price = context.price_matrix[:, day_index]
            holding_cost = on_hand * price * context.holding_rate / 365.0
            penalty_cost = lost * price * context.stockout_margin
            total_demand += float(np.sum(day_demand, dtype=np.float64))
            total_served += float(np.sum(served, dtype=np.float64))
            total_stockout_days += int(np.count_nonzero(lost > 0))
            total_holding_cost += float(np.sum(holding_cost, dtype=np.float64))
            total_ordering_cost += (
                float(np.count_nonzero(ordered_quantity)) * context.order_cost
            )
            total_penalty_cost += float(np.sum(penalty_cost, dtype=np.float64))
            total_on_hand += float(np.sum(on_hand, dtype=np.float64))

    fill_rate = total_served / total_demand if total_demand else 1.0
    average_inventory = total_on_hand / (item_count * eval_day_count)
    elapsed = time.perf_counter() - started
    if not _TOTALS_RUNTIME_LOGGED:
        LOGGER.info(
            "simulate_totals: %d items x %d days; runtime=%.3f seconds",
            item_count,
            eval_day_count,
            elapsed,
        )
        _TOTALS_RUNTIME_LOGGED = True
    return (
        total_holding_cost + total_ordering_cost + total_penalty_cost,
        fill_rate,
        total_stockout_days,
        average_inventory,
    )


def build_policy_for_window(
    demand_df: pd.DataFrame,
    window: tuple[int, int],
    config: dict | None = None,
) -> pd.DataFrame:
    """Build the classical policy strictly before the evaluation window."""
    project_config = config or load_config()
    as_of_day = int(window[0]) - 1
    return calculate_classical_policy(
        demand_df,
        project_config,
        as_of_day=as_of_day,
    )


def _summary_by_item(daily_log: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily simulation rows into per-item inventory metrics."""
    summary = (
        daily_log.groupby("id", observed=True)
        .agg(
            demand=("demand", "sum"),
            served=("served", "sum"),
            stockout_days=("stockout", "sum"),
            orders=("order_qty", lambda values: int((values > 0).sum())),
            average_on_hand=("on_hand", "mean"),
            average_days_of_cover=(
                "days_of_cover",
                lambda values: values[np.isfinite(values)].mean(),
            ),
            holding_cost=("holding_cost", "sum"),
            ordering_cost=("ordering_cost", "sum"),
            stockout_penalty_cost=("stockout_penalty_cost", "sum"),
        )
        .reset_index()
    )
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
        "orders": int(summary["orders"].sum()),
        "average_on_hand": float(daily_log["on_hand"].mean()),
        "average_days_of_cover": float(
            daily_log.loc[
                np.isfinite(daily_log["days_of_cover"]),
                "days_of_cover",
            ].mean()
        ),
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
    config: dict | None = None,
    shipping_data: pd.DataFrame | None = None,
    item_shipping_modes: Mapping[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate all items with vectorized state updates and a 28-day warm-up."""
    started = time.perf_counter()
    start_day, end_day = map(int, window)
    if start_day > end_day:
        raise ValueError("window start must be <= window end")
    if lead_time_multiplier <= 0:
        raise ValueError("lead_time_multiplier must be positive")
    if demand_spike_pct < -100:
        raise ValueError("demand_spike_pct cannot be below -100")
    if extra_supplier_delay_days < 0:
        raise ValueError("extra_supplier_delay_days cannot be negative")

    required_policy = {"id", "d_bar", "L", "ROP", "EOQ"}
    required_demand = {"id", "d_num", "sales", "sell_price"}
    if not required_policy.issubset(policy_df.columns):
        raise ValueError(f"policy_df missing {sorted(required_policy - set(policy_df.columns))}")
    if not required_demand.issubset(demand_df.columns):
        raise ValueError(f"demand_df missing {sorted(required_demand - set(demand_df.columns))}")

    project_config = config or load_config()
    inventory_config = project_config["inventory"]
    policy = policy_df.copy()
    policy["id"] = policy["id"].astype(str)
    policy = policy.drop_duplicates("id").set_index("id")
    item_ids = policy.index.to_numpy(dtype=object)
    item_count = len(item_ids)
    if item_count == 0:
        raise ValueError("No item policies were supplied")
    item_positions = {item_id: position for position, item_id in enumerate(item_ids)}

    history_start = start_day - WARMUP_DAYS
    simulation_days = np.arange(history_start, end_day + 1, dtype=np.int32)
    day_count = len(simulation_days)
    warmup_count = start_day - history_start
    eval_day_count = end_day - start_day + 1
    demand_matrix = np.zeros((item_count, day_count), dtype=np.float32)
    price_matrix = np.full((item_count, day_count), np.nan, dtype=np.float32)

    observations = demand_df.loc[
        demand_df["d_num"].between(history_start, end_day),
        ["id", "d_num", "sales", "sell_price"],
    ].copy()
    observations["id"] = observations["id"].astype(str)
    observations["item_position"] = observations["id"].map(item_positions)
    observations = observations.dropna(subset=["item_position"])
    row_indices = observations["item_position"].to_numpy(dtype=np.int32)
    day_indices = (
        observations["d_num"].to_numpy(dtype=np.int32) - history_start
    )
    demand_matrix[row_indices, day_indices] = observations["sales"].to_numpy(
        dtype=np.float32
    )
    price_matrix[row_indices, day_indices] = observations["sell_price"].to_numpy(
        dtype=np.float32
    )
    for day_index in range(1, day_count):
        missing_price = np.isnan(price_matrix[:, day_index])
        price_matrix[missing_price, day_index] = price_matrix[
            missing_price, day_index - 1
        ]
    np.nan_to_num(price_matrix, copy=False, nan=0.0)

    shipping = (
        shipping_data.copy()
        if shipping_data is not None
        else load_shipping_data(project_config)
    )
    required_shipping = {"Shipping Mode", "Days for shipping (real)"}
    missing_shipping = required_shipping.difference(shipping.columns)
    if missing_shipping:
        raise ValueError(
            f"shipping_data missing columns: {sorted(missing_shipping)}"
        )
    mode_frequencies = shipping["Shipping Mode"].value_counts(normalize=True)
    if item_shipping_modes is not None:
        missing_modes = set(map(str, item_ids)).difference(item_shipping_modes)
        if missing_modes:
            raise ValueError(
                f"item_shipping_modes missing item IDs: {sorted(missing_modes)[:5]}"
            )
        item_modes = np.array(
            [item_shipping_modes[str(item_id)] for item_id in item_ids],
            dtype=object,
        )
    else:
        if "item_id" in demand_df.columns:
            item_names = (
                demand_df[["id", "item_id"]]
                .drop_duplicates("id")
                .set_index("id")["item_id"]
            )
        else:
            item_names = pd.Series(item_ids, index=item_ids)
        item_modes = np.array([
            assign_shipping_mode(
                str(item_names.get(item_id, item_id)),
                mode_frequencies,
            )
            for item_id in item_ids
        ], dtype=object)
    lead_time_values = {
        mode: np.maximum(
            group["Days for shipping (real)"].to_numpy(dtype=np.int16),
            1,
        )
        for mode, group in shipping.groupby("Shipping Mode", observed=True)
    }

    lead_samples = np.empty(
        (item_count, LEAD_TIME_SAMPLES_PER_ITEM),
        dtype=np.int16,
    )
    for mode, values in lead_time_values.items():
        mode_items = np.flatnonzero(item_modes == mode)
        if len(mode_items):
            lead_samples[mode_items] = rng.choice(
                values,
                size=(len(mode_items), LEAD_TIME_SAMPLES_PER_ITEM),
                replace=True,
            )
    lead_cursor = np.zeros(item_count, dtype=np.int32)

    reorder_point = np.maximum(policy.loc[item_ids, "ROP"].to_numpy(dtype=np.float32), 0.0)
    if "Q" in policy:
        order_quantity = np.maximum(
            policy.loc[item_ids, "Q"].to_numpy(dtype=np.int32),
            1,
        )
    else:
        order_quantity = np.maximum(
            np.ceil(policy.loc[item_ids, "EOQ"].to_numpy(dtype=np.float32)).astype(np.int32),
            1,
        )
    on_hand = reorder_point + order_quantity
    pending_quantity = np.zeros(item_count, dtype=np.float32)

    max_lead = int(lead_samples.max()) if lead_samples.size else 1
    max_effective_lead = (
        int(np.ceil(max_lead * lead_time_multiplier))
        + extra_supplier_delay_days
    )
    arrival_schedule = np.zeros(
        (item_count, day_count + max_effective_lead + 1),
        dtype=np.float32,
    )
    served_log = np.zeros((item_count, eval_day_count), dtype=np.float32)
    lost_log = np.zeros_like(served_log)
    stockout_log = np.zeros((item_count, eval_day_count), dtype=np.int8)
    on_hand_log = np.zeros_like(served_log)
    position_log = np.zeros_like(served_log)
    pending_log = np.zeros_like(served_log)
    arrivals_log = np.zeros_like(served_log)
    price_log = np.zeros_like(served_log)
    order_log = np.zeros_like(served_log)
    lead_log = np.full_like(served_log, np.nan, dtype=np.float32)
    cover_log = np.zeros_like(served_log)
    holding_log = np.zeros_like(served_log)
    ordering_log = np.zeros_like(served_log)
    penalty_log = np.zeros_like(served_log)
    cumulative_demand = np.concatenate(
        [
            np.zeros((item_count, 1), dtype=np.float64),
            np.cumsum(demand_matrix, axis=1, dtype=np.float64),
        ],
        axis=1,
    )

    holding_rate = float(inventory_config["holding_rate_annual"])
    order_cost = float(inventory_config["order_cost"])
    stockout_margin = float(inventory_config["stockout_penalty_margin"])
    item_indices = np.arange(item_count)

    for day_index, day in enumerate(simulation_days):
        arrivals = arrival_schedule[:, day_index]
        on_hand += arrivals
        pending_quantity -= arrivals

        day_demand = demand_matrix[:, day_index] * (
            1.0 + demand_spike_pct / 100.0
        )
        served = np.minimum(on_hand, day_demand)
        lost = np.maximum(day_demand - served, 0.0)
        on_hand -= served

        inventory_position = on_hand + pending_quantity
        needs_order = inventory_position <= reorder_point
        order_rows = np.flatnonzero(needs_order)
        ordered_quantity = np.zeros(item_count, dtype=np.float32)
        sampled_lead = np.zeros(item_count, dtype=np.int16)
        if len(order_rows):
            sample_indices = (
                lead_cursor[order_rows] % LEAD_TIME_SAMPLES_PER_ITEM
            )
            sampled_lead[order_rows] = lead_samples[order_rows, sample_indices]
            lead_cursor[order_rows] += 1
            order_lead = np.maximum(
                1,
                np.ceil(
                    sampled_lead[order_rows] * lead_time_multiplier
                ).astype(np.int32) + int(extra_supplier_delay_days),
            )
            arrivals_on = day_index + order_lead
            arrival_schedule[order_rows, arrivals_on] += order_quantity[order_rows]
            pending_quantity[order_rows] += order_quantity[order_rows]
            ordered_quantity[order_rows] = order_quantity[order_rows]
            inventory_position[order_rows] += order_quantity[order_rows]
            sampled_lead[order_rows] = order_lead.astype(np.int16)

        if day >= start_day:
            eval_index = int(day - start_day)
            price = price_matrix[:, day_index]
            holding_cost = on_hand * price * holding_rate / 365.0
            penalty_cost = lost * price * stockout_margin
            history_start_index = max(0, day_index - WARMUP_DAYS)
            history_length = day_index - history_start_index
            historical_demand = (
                cumulative_demand[:, day_index]
                - cumulative_demand[:, history_start_index]
            )
            rolling_mean = np.divide(
                historical_demand,
                history_length,
                out=np.zeros(item_count, dtype=np.float64),
                where=history_length > 0,
            )
            days_cover = np.divide(
                on_hand,
                rolling_mean,
                out=np.full(item_count, np.inf, dtype=np.float64),
                where=rolling_mean > 0,
            )

            served_log[:, eval_index] = served
            lost_log[:, eval_index] = lost
            stockout_log[:, eval_index] = lost > 0
            on_hand_log[:, eval_index] = on_hand
            position_log[:, eval_index] = inventory_position
            pending_log[:, eval_index] = pending_quantity
            arrivals_log[:, eval_index] = arrivals
            price_log[:, eval_index] = price
            order_log[:, eval_index] = ordered_quantity
            lead_log[order_rows, eval_index] = sampled_lead[order_rows]
            cover_log[:, eval_index] = days_cover
            holding_log[:, eval_index] = holding_cost
            ordering_log[:, eval_index] = np.where(
                ordered_quantity > 0,
                order_cost,
                0.0,
            )
            penalty_log[:, eval_index] = penalty_cost

    eval_days = np.arange(start_day, end_day + 1, dtype=np.int32)
    def flatten_item_day(values: np.ndarray) -> np.ndarray:
        return values.T.reshape(-1)

    daily_log = pd.DataFrame({
        "id": np.tile(item_ids, eval_day_count),
        "d_num": np.repeat(eval_days, item_count),
        "demand": flatten_item_day(
            demand_matrix[:, warmup_count:] * (1.0 + demand_spike_pct / 100.0)
        ),
        "served": flatten_item_day(served_log),
        "lost_sales": flatten_item_day(lost_log),
        "stockout": flatten_item_day(stockout_log),
        "on_hand": flatten_item_day(on_hand_log),
        "inventory_position": flatten_item_day(position_log),
        "pending_quantity": flatten_item_day(pending_log),
        "arrivals": flatten_item_day(arrivals_log),
        "order_qty": flatten_item_day(order_log),
        "lead_time": flatten_item_day(lead_log),
        "shipping_mode": np.tile(item_modes, eval_day_count),
        "price": flatten_item_day(price_log),
        "days_of_cover": flatten_item_day(cover_log),
        "holding_cost": flatten_item_day(holding_log),
        "ordering_cost": flatten_item_day(ordering_log),
        "stockout_penalty_cost": flatten_item_day(penalty_log),
    })
    daily_log["total_cost"] = (
        daily_log["holding_cost"]
        + daily_log["ordering_cost"]
        + daily_log["stockout_penalty_cost"]
    )
    summary = _summary_by_item(daily_log)
    elapsed = time.perf_counter() - started
    item_orders = summary.loc[summary["id"] != "TOTAL", "orders"]
    median_orders = float(item_orders.median()) if len(item_orders) else 0.0
    LOGGER.info(
        "Vectorized simulation: %d items x %d evaluation days; runtime=%.3f seconds",
        item_count,
        eval_day_count,
        elapsed,
    )
    LOGGER.info("Median orders per item: %.1f", median_orders)
    return daily_log, summary


def run_classical_simulation(
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build policy before policy_eval, then simulate the evaluation window."""
    project_config = config or load_config()
    data_path = PROJECT_ROOT / project_config["paths"]["processed"] / "m5_sample.parquet"
    demand = pd.read_parquet(data_path)

    window = tuple(int(day) for day in project_config["split"]["policy_eval"])
    policy = build_policy_for_window(demand, window, project_config)
    daily_log, summary = simulate(
        policy,
        demand,
        window,
        np.random.default_rng(int(project_config["seed"])),
        config=project_config,
    )

    output_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    table_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    output_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)
    daily_path = output_dir / "classical_simulation_daily.parquet"
    summary_path = table_dir / "classical_simulation_summary.csv"
    policy_path = table_dir / "classical_policy.csv"
    policy.to_csv(policy_path, index=False)
    daily_log.to_parquet(daily_path, index=False)
    summary.to_csv(summary_path, index=False)
    LOGGER.info(
        "Saved policy, daily log, and summary to %s, %s, and %s",
        policy_path,
        daily_path,
        summary_path,
    )
    return daily_log, summary


def main() -> None:
    """Run the classical policy simulation on policy_eval."""
    run_classical_simulation()


if __name__ == "__main__":
    main()
