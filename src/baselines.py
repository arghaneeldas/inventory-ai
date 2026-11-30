"""Generate naive demand baselines for the M5 test window."""

import logging

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config
from src.metrics import rmse, wape


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)


def build_baselines(frame: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score test-window baselines using demand observed only through valid_end."""
    valid_end = int(config["split"]["valid_end"])
    test_end = int(config["split"]["test_end"])
    test_start = valid_end + 1

    frame = frame.sort_values(["id", "d_num"], kind="stable").copy()
    observed = frame.loc[frame["d_num"] <= valid_end]
    test = frame.loc[frame["d_num"].between(test_start, test_end)].copy()
    if test.empty:
        raise ValueError("The configured test window contains no M5 rows")

    latest = (
        observed.loc[observed["d_num"] == valid_end, ["id", "sales"]]
        .set_index("id")["sales"]
    )
    test["naive"] = test["id"].map(latest).astype("float32")

    seasonal_values = {}
    for offset in range(7):
        day = valid_end - 6 + offset
        values = (
            observed.loc[observed["d_num"] == day, ["id", "sales"]]
            .set_index("id")["sales"]
        )
        seasonal_values[day] = values

    seasonal = np.zeros(len(test), dtype=np.float32)
    test_ids = test["id"].to_numpy()
    test_days = test["d_num"].to_numpy()
    for position, (item_id, day) in enumerate(zip(test_ids, test_days)):
        offset = (int(day) - test_start) % 7
        day_in_week = valid_end - 6 + offset
        value = seasonal_values[day_in_week].get(item_id, np.nan)
        seasonal[position] = value
    test["seasonal_naive"] = seasonal

    moving_average = (
        observed.loc[
            observed["d_num"].between(valid_end - 27, valid_end)
        ]
        .groupby("id", observed=True)["sales"]
        .mean()
    )
    test["moving_average_28"] = test["id"].map(moving_average).astype("float32")

    forecast = test.loc[:, [
        "id",
        "d_num",
        "date",
        "sales",
        "naive",
        "seasonal_naive",
        "moving_average_28",
    ]].rename(columns={"sales": "y_true"}).copy()

    metric_rows = []
    for name, column in (
        ("Naive", "naive"),
        ("Seasonal naive", "seasonal_naive"),
        ("Moving average 28", "moving_average_28"),
    ):
        metric_rows.append({
            "model": name,
            "wape": wape(forecast["y_true"], forecast[column]),
            "rmse": rmse(forecast["y_true"], forecast[column]),
        })
    metrics = pd.DataFrame(metric_rows)
    return metrics, forecast


def run_baselines(config: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run baselines and save metrics and per-row forecasts."""
    project_config = config or load_config()
    input_path = PROJECT_ROOT / project_config["paths"]["processed"] / "m5_sample.parquet"
    frame = pd.read_parquet(input_path)

    metrics, forecast = build_baselines(frame, project_config)

    processed_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    tables_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    processed_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = tables_dir / "baselines.csv"
    forecast_path = processed_dir / "baseline_forecasts.parquet"
    metrics.to_csv(metrics_path, index=False)
    forecast.to_parquet(forecast_path, index=False)

    LOGGER.info("Baseline test window: d_%d to d_%d", project_config["split"]["valid_end"] + 1, project_config["split"]["test_end"])
    LOGGER.info("Baseline forecast rows: %d", len(forecast))
    LOGGER.info("Saved baseline metrics to %s", metrics_path)
    LOGGER.info("Saved baseline forecasts to %s", forecast_path)
    return metrics, forecast


def main() -> None:
    """Run baseline preparation as a standalone module."""
    run_baselines()


if __name__ == "__main__":
    main()
