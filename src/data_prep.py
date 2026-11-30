"""Prepare the M5 sample for downstream inventory forecasting."""

import logging
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, load_config


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
LOGGER = logging.getLogger(__name__)


def _category_columns(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Convert repeated text identifiers and labels to category dtype."""
    for column in columns:
        if column in frame.columns:
            frame[column] = frame[column].astype("category")
    return frame


def prepare_m5(config: dict | None = None) -> pd.DataFrame:
    """Filter, melt, merge, downcast, and save the configured M5 sample."""
    project_config = config or load_config()
    seed = int(project_config["seed"])
    del seed  # Randomness is not used by this deterministic preparation step.

    raw_m5 = PROJECT_ROOT / project_config["paths"]["raw_m5"]
    processed_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    stores = project_config["sample"]["stores"]
    departments = project_config["sample"]["depts"]

    sales_path = raw_m5 / "sales_train_validation.csv"
    calendar_path = raw_m5 / "calendar.csv"
    prices_path = raw_m5 / "sell_prices.csv"

    sales_wide = pd.read_csv(sales_path)
    sample = sales_wide.loc[
        sales_wide["store_id"].isin(stores)
        & sales_wide["dept_id"].isin(departments)
    ].copy()
    LOGGER.info(
        "Sampled %d M5 items for stores=%s and departments=%s",
        len(sample),
        stores,
        departments,
    )

    day_columns = [column for column in sample.columns if column.startswith("d_")]
    id_columns = [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
    ]
    long_frame = sample.melt(
        id_vars=id_columns,
        value_vars=day_columns,
        var_name="d",
        value_name="sales",
    )
    LOGGER.info("Rows before calendar and price merges: %d", len(long_frame))

    calendar = pd.read_csv(calendar_path)
    calendar = calendar.loc[:, [
        "date",
        "wm_yr_wk",
        "weekday",
        "wday",
        "month",
        "year",
        "d",
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2",
        "snap_CA",
        "snap_TX",
        "snap_WI",
    ]]
    long_frame = long_frame.merge(calendar, on="d", how="left", validate="many_to_one")

    prices = pd.read_csv(prices_path)
    long_frame = long_frame.merge(
        prices,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left",
        validate="many_to_one",
    )

    rows_before_fake_zero_removal = len(long_frame)
    long_frame = long_frame.loc[long_frame["sell_price"].notna()].copy()
    LOGGER.info(
        "Rows after removing missing-price launches: %d (removed %d fake-zero candidates)",
        len(long_frame),
        rows_before_fake_zero_removal - len(long_frame),
    )

    long_frame["d_num"] = long_frame["d"].str.removeprefix("d_").astype("int16")
    long_frame["date"] = pd.to_datetime(long_frame["date"], format="%Y-%m-%d")
    long_frame["sales"] = long_frame["sales"].astype("float32")
    long_frame["sell_price"] = long_frame["sell_price"].astype("float32")

    integer_columns = ["wm_yr_wk", "wday", "month", "year"]
    for column in integer_columns:
        if column in long_frame.columns:
            long_frame[column] = pd.to_numeric(
                long_frame[column], downcast="integer"
            )

    snap_columns = [
        column
        for column in ("snap_CA", "snap_TX", "snap_WI")
        if column in long_frame.columns
    ]
    for column in snap_columns:
        long_frame[column] = pd.to_numeric(
            long_frame[column], downcast="integer"
        )

    category_columns = id_columns + [
        "weekday",
        "event_name_1",
        "event_type_1",
        "event_name_2",
        "event_type_2",
    ]
    long_frame = _category_columns(long_frame, category_columns)
    long_frame = long_frame.sort_values(
        ["id", "d_num"], kind="stable"
    ).reset_index(drop=True)

    output_path = processed_dir / "m5_sample.parquet"
    long_frame.to_parquet(output_path, index=False)

    memory_mib = long_frame.memory_usage(deep=True).sum() / (1024 * 1024)
    zero_sales_percent = (
        float((long_frame["sales"] == 0).mean() * 100.0)
        if len(long_frame)
        else 0.0
    )
    LOGGER.info(
        "Rows before melt/filter pipeline: %d; saved rows: %d",
        len(sales_wide),
        len(long_frame),
    )
    LOGGER.info(
        "Memory used: %.2f MiB; items: %d; zero-sales days: %.2f%%",
        memory_mib,
        long_frame["id"].nunique(),
        zero_sales_percent,
    )
    LOGGER.info("Saved prepared M5 data to %s", output_path)
    return long_frame


def main() -> None:
    """Run M5 data preparation."""
    prepare_m5()


if __name__ == "__main__":
    main()
