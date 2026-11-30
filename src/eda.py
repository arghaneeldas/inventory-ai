"""Exploratory data analysis for M5 and DataCo."""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.ensemble import IsolationForest

from src.config import PROJECT_ROOT, load_config


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)
sns.set_theme(style="whitegrid")


def _figure_path(config: dict, filename: str) -> Path:
    """Return an absolute figure path and ensure its directory exists."""
    figure_dir = PROJECT_ROOT / config["paths"]["outputs"] / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    return figure_dir / filename


def plot_daily_sales(frame: pd.DataFrame, config: dict) -> pd.Series:
    """Plot total daily sales and return the daily series."""
    daily = frame.groupby("date", observed=True)["sales"].sum().astype("float32")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily.index, daily.values, linewidth=0.8)
    ax.set(title="Total Daily M5 Sales", xlabel="Date", ylabel="Units")
    fig.tight_layout()
    fig.savefig(_figure_path(config, "total_daily_sales.png"), dpi=150)
    plt.close(fig)
    return daily


def plot_seasonality(frame: pd.DataFrame, config: dict) -> tuple[pd.Series, pd.Series]:
    """Plot mean sales by weekday and month."""
    weekday = frame.groupby("wday", observed=True)["sales"].mean()
    month = frame.groupby("month", observed=True)["sales"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    weekday_names = ["Sat", "Sun", "Mon", "Tue", "Wed", "Thu", "Fri"]
    weekday_labels = [weekday_names[int(day) - 1] for day in weekday.index]
    axes[0].bar(weekday_labels, weekday.values)
    axes[0].set(title="Sales by weekday", xlabel="Day", ylabel="Mean units")
    axes[1].bar(month.index, month.values)
    axes[1].set(title="Sales by month", xlabel="Month", ylabel="Mean units")
    fig.tight_layout()
    fig.savefig(_figure_path(config, "seasonality.png"), dpi=150)
    plt.close(fig)
    return weekday, month


def plot_events(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Plot event-type and SNAP effects with uplift percentages."""
    event = (
        frame.assign(event_type=frame["event_type_1"].astype("object").fillna("None"))
        .groupby("event_type", observed=True)["sales"]
        .mean()
        .sort_values(ascending=False)
        .rename("mean_sales")
        .reset_index()
    )
    event["uplift_pct"] = (
        event["mean_sales"] / event.loc[event["event_type"] == "None", "mean_sales"].iloc[0]
        - 1.0
    ) * 100.0

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.barplot(data=event, x="event_type", y="mean_sales", ax=axes[0])
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].set(title="Mean sales by event type", xlabel="", ylabel="Units")

    snap_col = config["sample"]["state_snap_col"]
    snap = frame.groupby(snap_col, observed=True)["sales"].mean()
    axes[1].bar(["No SNAP", "SNAP"], snap.reindex([0, 1]).values)
    axes[1].set(title="SNAP effect", xlabel="", ylabel="Mean units")
    fig.tight_layout()
    fig.savefig(_figure_path(config, "events_snap.png"), dpi=150)
    plt.close(fig)
    return event


def plot_prices(frame: pd.DataFrame, config: dict) -> None:
    """Plot price versus demand for up to six representative items."""
    item_ids = frame["item_id"].dropna().drop_duplicates().head(6).tolist()
    for item_id in item_ids:
        item = frame.loc[frame["item_id"] == item_id].sort_values("date")
        item = item.dropna(subset=["sell_price", "sales"])
        if item.empty:
            continue
        item["price_bin"] = pd.cut(item["sell_price"], bins=8)
        binned = item.groupby("price_bin", observed=True)["sales"].mean().reset_index()
        binned["price_mid"] = binned["price_bin"].apply(
            lambda interval: interval.mid if isinstance(interval, pd.Interval) else np.nan
        )

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(item["sell_price"], item["sales"], alpha=0.15, s=8)
        ax.plot(binned["price_mid"], binned["sales"], color="red", marker="o")
        ax.set(title=f"Price vs demand: {item_id}", xlabel="Price", ylabel="Sales")
        fig.tight_layout()
        safe_name = str(item_id).replace("/", "_")
        fig.savefig(_figure_path(config, f"price_demand_{safe_name}.png"), dpi=150)
        plt.close(fig)


def plot_intermittency(frame: pd.DataFrame, config: dict) -> pd.Series:
    """Plot each item's percentage of zero-sales days."""
    zero_percent = frame.groupby("id", observed=True)["sales"].apply(
        lambda values: float((values == 0).mean() * 100.0)
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(zero_percent, bins=30)
    ax.set(title="Intermittency: zero-sales days per item", xlabel="Zero-sales days (%)", ylabel="Items")
    fig.tight_layout()
    fig.savefig(_figure_path(config, "zero_sales_distribution.png"), dpi=150)
    plt.close(fig)
    return zero_percent


def plot_decomposition(daily: pd.Series, config: dict) -> pd.DataFrame:
    """Plot weekly seasonal decomposition of total daily sales."""
    result = seasonal_decompose(daily, model="additive", period=7, extrapolate_trend="period")
    fig = result.plot()
    fig.set_size_inches(12, 8)
    fig.tight_layout()
    fig.savefig(_figure_path(config, "seasonal_decomposition.png"), dpi=150)
    plt.close(fig)
    return pd.DataFrame({
        "trend": result.trend,
        "seasonal": result.seasonal,
        "resid": result.resid,
    })


def plot_acf_pacf(daily: pd.Series, config: dict) -> None:
    """Plot ACF and PACF for lag justification."""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    plot_acf(daily.dropna(), lags=60, ax=axes[0])
    plot_pacf(daily.dropna(), lags=60, ax=axes[1], method="ywm")
    axes[0].set_title("Daily sales ACF")
    axes[1].set_title("Daily sales PACF")
    fig.tight_layout()
    fig.savefig(_figure_path(config, "acf_pacf.png"), dpi=150)
    plt.close(fig)


def find_and_plot_anomalies(
    daily: pd.Series,
    config: dict,
    frame: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Find residual z-score and IsolationForest anomalies in daily totals."""
    decomposition = seasonal_decompose(
        daily,
        model="additive",
        period=7,
        extrapolate_trend="period",
    )
    residual = decomposition.resid.dropna()
    residual_mean = residual.mean()
    residual_std = residual.std(ddof=0)
    z_scores = (
        (residual - residual_mean) / residual_std
        if residual_std
        else pd.Series(0.0, index=residual.index)
    )
    z_anomaly = z_scores.abs() > 3.5

    model = IsolationForest(
        n_estimators=100,
        contamination=0.01,
        random_state=int(config["seed"]),
    )
    iso_anomaly = model.fit_predict(daily.to_numpy().reshape(-1, 1)) == -1
    iso_series = pd.Series(iso_anomaly, index=daily.index)

    anomalies = pd.DataFrame({
        "date": daily.index,
        "daily_sales": daily.values,
        "z_score": z_scores.reindex(daily.index).values,
        "z_anomaly": z_scores.reindex(daily.index).abs().gt(3.5).fillna(False).values,
        "isolation_forest": iso_series.values,
    })
    flagged = anomalies.loc[anomalies["z_anomaly"] | anomalies["isolation_forest"]]

    if frame is not None:
        event_by_date = (
            frame.loc[:, ["date", "event_name_1"]]
            .assign(event_name_1=lambda values: values["event_name_1"].astype("object"))
            .drop_duplicates("date")
            .set_index("date")["event_name_1"]
        )
        flagged = flagged.copy()
        flagged["event_name_1"] = flagged["date"].map(event_by_date)
        flagged["event_name_1"] = flagged["event_name_1"].fillna("").astype(str)
    else:
        flagged = flagged.copy()
        flagged["event_name_1"] = ""

    table_path = PROJECT_ROOT / config["paths"]["outputs"] / "tables" / "anomalies.csv"
    table_path.parent.mkdir(parents=True, exist_ok=True)
    flagged.to_csv(table_path, index=False)

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(daily.index, daily.values, linewidth=0.8, label="Daily sales")
    ax.scatter(
        flagged["date"],
        flagged["daily_sales"],
        color="red",
        s=18,
        label="Anomaly",
    )
    ax.set(title="Daily sales anomalies", xlabel="Date", ylabel="Units")
    ax.legend()
    fig.tight_layout()
    fig.savefig(_figure_path(config, "daily_sales_anomalies.png"), dpi=150)
    plt.close(fig)
    return anomalies


def plot_dataco(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Plot DataCo shipping-time distribution and late-delivery rates."""
    dataco_path = (
        PROJECT_ROOT
        / config["paths"]["raw_dataco"]
        / "DataCoSupplyChainDataset.csv"
    )
    dataco = pd.read_csv(dataco_path, encoding="latin-1")

    shipping_days = dataco["Days for shipping (real)"].dropna()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(shipping_days, bins=range(int(shipping_days.min()), int(shipping_days.max()) + 2))
    ax.set(title="DataCo real shipping days", xlabel="Days", ylabel="Orders")
    fig.tight_layout()
    fig.savefig(_figure_path(config, "dataco_shipping_days.png"), dpi=150)
    plt.close(fig)

    late_by_mode = (
        dataco.groupby("Shipping Mode", observed=True)["Late_delivery_risk"]
        .mean()
        .sort_values(ascending=False)
        .rename("late_delivery_rate")
        .reset_index()
    )
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=late_by_mode, x="Shipping Mode", y="late_delivery_rate", ax=ax)
    ax.tick_params(axis="x", rotation=20)
    ax.set(title="Late-delivery rate by shipping mode", ylabel="Rate")
    fig.tight_layout()
    fig.savefig(_figure_path(config, "dataco_late_delivery.png"), dpi=150)
    plt.close(fig)
    return dataco, late_by_mode


def run_eda(config: dict | None = None) -> dict[str, object]:
    """Run all configured EDA analyses and save figures."""
    project_config = config or load_config()
    m5_path = PROJECT_ROOT / project_config["paths"]["processed"] / "m5_sample.parquet"
    frame = pd.read_parquet(m5_path)

    daily = plot_daily_sales(frame, project_config)
    weekday, month = plot_seasonality(frame, project_config)
    event = plot_events(frame, project_config)
    plot_prices(frame, project_config)
    zero_percent = plot_intermittency(frame, project_config)
    plot_decomposition(daily, project_config)
    plot_acf_pacf(daily, project_config)
    anomalies = find_and_plot_anomalies(daily, project_config, frame)
    dataco, late_by_mode = plot_dataco(project_config)

    findings = {
        "daily_sales": daily,
        "weekday_seasonality": weekday,
        "monthly_seasonality": month,
        "event_uplift": event,
        "zero_sales_percent": zero_percent,
        "anomalies": anomalies,
        "dataco": dataco,
        "late_delivery_by_mode": late_by_mode,
    }

    LOGGER.info("EDA complete: %d figure families saved", 9)
    LOGGER.info(
        "Anomalies: %d z-score or IsolationForest observations",
        int((anomalies["z_anomaly"] | anomalies["isolation_forest"]).sum()),
    )
    LOGGER.info(
        "Median item zero-sales percentage: %.2f%%",
        float(zero_percent.median()),
    )
    return findings


def main() -> None:
    """Run EDA as a standalone module."""
    run_eda()


if __name__ == "__main__":
    main()
