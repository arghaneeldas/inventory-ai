"""Create leakage-safe item features for M5 demand forecasting."""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)


def _zero_streak(series: pd.Series) -> pd.Series:
    """Return consecutive zero-sales length for a 28-day-shifted sales series."""
    is_zero = series.eq(0)
    reset_groups = (~is_zero).cumsum()
    streak = is_zero.groupby(reset_groups).cumsum()
    return streak.astype("int16")


def build_features(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Build shifted and calendar features without using future demand."""
    features = frame.copy()
    features = features.sort_values(["id", "d_num"], kind="stable").reset_index(drop=True)

    required = {"id", "d_num", "sales", "sell_price"}
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    train_end = int(config["split"]["train_end"])
    sales_shifted = features.groupby("id", observed=True)["sales"].shift(28)
    for lag in (28, 35, 42, 56):
        lag_values = features.groupby("id", observed=True)["sales"].shift(lag)
        features[f"lag_{lag}"] = lag_values.astype("float32")

    for window in (7, 28, 56):
        shifted_window = sales_shifted.groupby(features["id"], observed=True).rolling(
            window=window,
            min_periods=1,
        )
        features[f"rolling_mean_{window}"] = shifted_window.mean().reset_index(
            level=0, drop=True
        ).astype("float32")
        features[f"rolling_std_{window}"] = shifted_window.std(ddof=0).reset_index(
            level=0, drop=True
        ).fillna(0.0).astype("float32")

    features["price_change_1w"] = (
        features.groupby("id", observed=True)["sell_price"].pct_change(periods=7)
        .replace([np.inf, -np.inf], np.nan)
        .astype("float32")
    )
    features["price_pct_change_1w"] = features["price_change_1w"]

    dept_mean = features.groupby(
        ["dept_id", "d_num"], observed=True
    )["sell_price"].transform("mean")
    features["price_to_dept_mean"] = (
        features["sell_price"] / dept_mean
    ).replace([np.inf, -np.inf], np.nan).astype("float32")

    train = features.loc[features["d_num"] <= train_end]
    if "item_id" in train.columns:
        item_max = train.groupby("item_id", observed=True)["sell_price"].max()
        features["price_to_item_max"] = (
            features["sell_price"]
            / features["item_id"].map(item_max)
        ).replace([np.inf, -np.inf], np.nan).astype("float32")
        features["price_to_item_max_train"] = features["price_to_item_max"]
    else:
        item_max = train.groupby("id", observed=True)["sell_price"].max()
        features["price_to_item_max"] = (
            features["sell_price"] / features["id"].map(item_max)
        ).replace([np.inf, -np.inf], np.nan).astype("float32")
        features["price_to_item_max_train"] = features["price_to_item_max"]

    if "date" in features.columns:
        features["date"] = pd.to_datetime(features["date"])
    else:
        features["date"] = pd.Timestamp("2011-01-29") + pd.to_timedelta(
            features["d_num"] - 1, unit="D"
        )

    features["day_of_month"] = features["date"].dt.day.astype("int16")
    features["week_of_year"] = features["date"].dt.isocalendar().week.astype("int16")
    features["is_weekend"] = features["wday"].isin([1, 2]).astype("int8") if "wday" in features else 0
    features["is_closed"] = (features["date"].dt.month.eq(12) & features["date"].dt.day.eq(25)).astype("int8")

    if "event_type_1" in features:
        features["event_type_1"] = features["event_type_1"].astype("object").fillna("NoEvent")
        features["event_type_1"] = features["event_type_1"].astype("category")
    elif "event_name_1" in features:
        features["event_type_1"] = features["event_name_1"].astype("object").fillna("NoEvent")
        features["event_type_1"] = features["event_type_1"].astype("category")
    else:
        features["event_type_1"] = pd.Categorical(["NoEvent"] * len(features))

    is_event = features["event_type_1"].astype("object").ne("NoEvent")
    features["is_event"] = is_event.astype("int8")

    event_dates = features.loc[is_event, ["date"]].drop_duplicates()["date"].sort_values()
    event_dates = pd.DatetimeIndex(event_dates)
    if len(event_dates):
        date_values = features["date"].to_numpy(dtype="datetime64[ns]")
        next_positions = np.searchsorted(event_dates.to_numpy(dtype="datetime64[ns]"), date_values, side="left")
        previous_positions = np.searchsorted(event_dates.to_numpy(dtype="datetime64[ns]"), date_values, side="right") - 1

        days_to_next = np.full(len(features), np.nan, dtype="float32")
        valid_next = next_positions < len(event_dates)
        days_to_next[valid_next] = (
            event_dates.to_numpy(dtype="datetime64[ns]")[next_positions[valid_next]]
            - date_values[valid_next]
        ).astype("timedelta64[D]").astype("float32")

        days_since_last = np.full(len(features), np.nan, dtype="float32")
        valid_previous = previous_positions >= 0
        days_since_last[valid_previous] = (
            date_values[valid_previous]
            - event_dates.to_numpy(dtype="datetime64[ns]")[previous_positions[valid_previous]]
        ).astype("timedelta64[D]").astype("float32")
        features["days_to_next_event"] = days_to_next
        features["days_since_last_event"] = days_since_last
    else:
        features["days_to_next_event"] = np.nan
        features["days_since_last_event"] = np.nan

    if "snap_CA" in features:
        features["snap_CA"] = pd.to_numeric(features["snap_CA"], downcast="integer")
    else:
        features["snap_CA"] = np.int8(0)

    features["zero_sales_streak"] = (
        sales_shifted.groupby(features["id"], observed=True).transform(_zero_streak)
        .fillna(0)
        .astype("int16")
    )

    item_target = train.groupby("id", observed=True)["sales"].mean()
    features["item_mean_sales_train"] = features["id"].map(item_target).astype("float32")
    if "store_id" in features:
        store_target = train.groupby("store_id", observed=True)["sales"].mean()
        features["store_mean_sales_train"] = (
            features["store_id"].map(store_target).astype("float32")
        )
    else:
        features["store_mean_sales_train"] = np.float32(0.0)

    for column in ("wday", "month", "year"):
        if column in features:
            features[column] = pd.to_numeric(features[column], downcast="integer")

    if "sell_price" in features:
        features["sell_price"] = features["sell_price"].astype("float32")
    features["sales"] = features["sales"].astype("float32")
    features["d_num"] = features["d_num"].astype("int16")

    return features


def prepare_features(config: dict | None = None) -> pd.DataFrame:
    """Load prepared M5 data, build features, and save parquet output."""
    project_config = config or load_config()
    input_path = PROJECT_ROOT / project_config["paths"]["processed"] / "m5_sample.parquet"
    output_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "features.parquet"

    frame = pd.read_parquet(input_path)
    features = build_features(frame, project_config)
    features.to_parquet(output_path, index=False)

    feature_columns = [
        column for column in features.columns
        if column not in frame.columns or column not in {
            "id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "d", "sales",
            "date", "wm_yr_wk", "weekday", "wday", "month", "year",
            "event_name_1", "event_type_1", "event_name_2", "event_type_2",
            "snap_CA", "snap_TX", "snap_WI", "sell_price", "d_num",
        }
    ]
    memory_mib = features.memory_usage(deep=True).sum() / (1024 * 1024)
    LOGGER.info("Final feature rows: %d", len(features))
    LOGGER.info("Number of feature columns: %d", len(feature_columns))
    LOGGER.info("Memory used: %.2f MiB", memory_mib)
    LOGGER.info("Saved features to %s", output_path)
    return features


def main() -> None:
    """Run feature preparation as a standalone module."""
    prepare_features()


if __name__ == "__main__":
    main()
