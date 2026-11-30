"""Create horizon-bucket demand features without future-sales leakage."""

import logging

import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)


def _zero_streak(series: pd.Series) -> pd.Series:
    """Return consecutive zero-sales lengths, preserving unknown leading values."""
    is_zero = series.eq(0)
    reset_groups = (~is_zero).cumsum()
    streak = is_zero.groupby(reset_groups).cumsum().astype("float32")
    return streak.where(series.notna())


def build_features(frame: pd.DataFrame, config: dict, shift: int) -> pd.DataFrame:
    """Build features using demand no newer than ``shift`` days before each row."""
    if shift < 1:
        raise ValueError("shift must be at least one day")

    features = frame.copy().sort_values(
        ["id", "d_num"], kind="stable"
    ).reset_index(drop=True)
    required = {"id", "d_num", "sales", "sell_price"}
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    grouped_sales = features.groupby("id", observed=True)["sales"]
    shifted_sales = grouped_sales.shift(shift)
    for lag in (shift, shift + 7, shift + 14, shift + 28):
        features[f"lag_{lag}"] = grouped_sales.shift(lag).astype("float32")

    shifted_grouped = shifted_sales.groupby(features["id"], observed=True)
    for window in (7, 28, 56):
        rolling = shifted_grouped.rolling(window=window, min_periods=window)
        features[f"rolling_mean_{window}"] = (
            rolling.mean().reset_index(level=0, drop=True).astype("float32")
        )
    features["rolling_std_28"] = (
        shifted_grouped.rolling(window=28, min_periods=28)
        .std()
        .reset_index(level=0, drop=True)
        .astype("float32")
    )
    features["zero_sales_streak"] = (
        shifted_sales.groupby(features["id"], observed=True)
        .transform(_zero_streak)
        .astype("float32")
    )

    features["price_change_1w"] = (
        features.groupby("id", observed=True)["sell_price"]
        .pct_change(periods=7)
        .replace([np.inf, -np.inf], np.nan)
        .astype("float32")
    )
    dept_mean_price = features.groupby(
        ["dept_id", "d_num"], observed=True
    )["sell_price"].transform("mean")
    features["price_to_dept_mean"] = (
        features["sell_price"] / dept_mean_price
    ).replace([np.inf, -np.inf], np.nan).astype("float32")

    train_end = int(config["split"]["train_end"])
    train_prices = features.loc[features["d_num"] <= train_end]
    price_group = "item_id" if "item_id" in features else "id"
    item_max_price = train_prices.groupby(price_group, observed=True)["sell_price"].max()
    features["price_to_item_max"] = (
        features["sell_price"] / features[price_group].map(item_max_price)
    ).replace([np.inf, -np.inf], np.nan).astype("float32")

    if "date" in features:
        features["date"] = pd.to_datetime(features["date"])
    else:
        features["date"] = pd.Timestamp("2011-01-29") + pd.to_timedelta(
            features["d_num"] - 1, unit="D"
        )
    features["day_of_month"] = features["date"].dt.day.astype("int8")
    features["is_weekend"] = (
        features["wday"].isin([1, 2]).astype("int8")
        if "wday" in features
        else np.int8(0)
    )
    features["is_closed"] = (
        features["date"].dt.month.eq(12) & features["date"].dt.day.eq(25)
    ).astype("int8")

    if "event_type_1" in features:
        event_type = features["event_type_1"].astype("object").fillna("NoEvent")
    elif "event_name_1" in features:
        event_type = features["event_name_1"].astype("object").fillna("NoEvent")
    else:
        event_type = pd.Series("NoEvent", index=features.index, dtype="object")
    features["event_type_1"] = event_type.astype("category")
    is_event = features["event_type_1"].astype("object").ne("NoEvent")
    features["is_event"] = is_event.astype("int8")

    event_dates = pd.DatetimeIndex(
        features.loc[is_event, "date"].drop_duplicates().sort_values()
    )
    if len(event_dates):
        all_dates = features["date"].to_numpy(dtype="datetime64[ns]")
        event_values = event_dates.to_numpy(dtype="datetime64[ns]")
        next_index = np.searchsorted(event_values, all_dates, side="left")
        previous_index = np.searchsorted(event_values, all_dates, side="right") - 1

        days_to_next = np.full(len(features), np.nan, dtype="float32")
        has_next = next_index < len(event_values)
        days_to_next[has_next] = (
            event_values[next_index[has_next]] - all_dates[has_next]
        ).astype("timedelta64[D]").astype("float32")
        days_since_last = np.full(len(features), np.nan, dtype="float32")
        has_previous = previous_index >= 0
        days_since_last[has_previous] = (
            all_dates[has_previous] - event_values[previous_index[has_previous]]
        ).astype("timedelta64[D]").astype("float32")
        features["days_to_next_event"] = days_to_next
        features["days_since_last_event"] = days_since_last
    else:
        features["days_to_next_event"] = np.nan
        features["days_since_last_event"] = np.nan

    for snap_column in ("snap_CA", "snap_TX", "snap_WI"):
        if snap_column in features:
            features[snap_column] = pd.to_numeric(
                features[snap_column], downcast="integer"
            )
    removed_columns = [
        column for column in (
            "year",
            "week_of_year",
            "item_mean_sales_train",
            "store_mean_sales_train",
            "price_pct_change_1w",
            "price_to_item_max_train",
        )
        if column in features
    ]
    features = features.drop(columns=removed_columns)

    features["sales"] = features["sales"].astype("float32")
    features["d_num"] = features["d_num"].astype("int16")
    return features


def prepare_features(config: dict | None = None) -> pd.DataFrame:
    """Build and save each configured horizon-shift feature set."""
    project_config = config or load_config()
    input_path = PROJECT_ROOT / project_config["paths"]["processed"] / "m5_sample.parquet"
    output_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(input_path)
    shifts = project_config["forecast"]["horizon_shifts"]
    feature_sets = []
    for shift in shifts:
        shifted_features = build_features(frame, project_config, int(shift))
        shifted_features["feature_shift"] = np.int8(shift)
        feature_sets.append(shifted_features)
    features = pd.concat(feature_sets, ignore_index=True)

    output_path = output_dir / "features.parquet"
    features.to_parquet(output_path, index=False)
    feature_columns = [
        column for column in features.columns
        if column not in frame.columns and column != "feature_shift"
    ]
    memory_mib = features.memory_usage(deep=True).sum() / (1024 * 1024)
    LOGGER.info(
        "Feature rows: %d across shifts=%s",
        len(features),
        shifts,
    )
    LOGGER.info("Engineered feature columns: %d", len(feature_columns))
    LOGGER.info("Memory used: %.2f MiB", memory_mib)
    LOGGER.info("Saved horizon-bucket features to %s", output_path)
    return features


def main() -> None:
    """Run feature preparation as a standalone module."""
    prepare_features()


if __name__ == "__main__":
    main()
