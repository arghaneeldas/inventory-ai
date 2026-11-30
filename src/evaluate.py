"""Combine saved forecast, risk, and policy artifacts into final results."""

import logging
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)


def _read_csv(path: Path, columns: set[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Required saved artifact is missing: {path}")
    frame = pd.read_csv(path)
    missing = columns.difference(frame.columns)
    if missing:
        raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
    return frame


def _markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    escape = lambda value: str(value).replace("|", r"\|").replace("\n", " ")
    lines = [
        "| " + " | ".join(escape(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(escape(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def _number(value: Any, decimals: int = 3) -> str:
    if pd.isna(value):
        return "—"
    return f"{float(value):,.{decimals}f}"


def _mean_std(mean: Any, std: Any, *, percent: bool = False) -> str:
    if pd.isna(mean):
        return "—"
    scale = 100 if percent else 1
    suffix = "%" if percent else ""
    mean_text = f"{float(mean) * scale:,.2f}{suffix}"
    if pd.isna(std):
        return mean_text
    return f"{mean_text} ± {float(std) * scale:,.2f}{suffix}"


def _forecast_section(
    metrics: pd.DataFrame,
    backtest: pd.DataFrame,
) -> tuple[str, str]:
    backtest_summary = (
        backtest.groupby("model", as_index=False, observed=True)
        .agg(
            origin_wape_min=("daily_wape", "min"),
            origin_wape_max=("daily_wape", "max"),
        )
    )
    combined = metrics.merge(
        backtest_summary,
        on="model",
        how="left",
        validate="one_to_one",
    )
    rows = []
    for row in combined.itertuples(index=False):
        rows.append([
            str(row.model),
            _number(row.daily_wape),
            _number(row.rmse),
            _number(row.weekly_total_wape),
            _number(row.bias),
            _number(row.q10_q90_coverage * 100, 2)
            + "%" if pd.notna(row.q10_q90_coverage) else "—",
            f"{_number(row.origin_wape_min)}–{_number(row.origin_wape_max)}",
        ])
    section = "\n".join([
        "## Forecasting",
        "",
        _markdown_table(
            [
                "Model",
                "Mean daily WAPE",
                "Mean RMSE",
                "Mean weekly-total WAPE",
                "Mean bias ratio",
                "Q10–Q90 coverage",
                "Origin daily WAPE range",
            ],
            rows,
        ),
    ])

    best_model = metrics.loc[metrics["daily_wape"].idxmin()]
    best_baseline = metrics.loc[
        metrics["model"].ne("LightGBM") & metrics["daily_wape"].notna()
    ].sort_values("daily_wape").iloc[0]
    best_origin_range = backtest.loc[
        backtest["model"] == best_model["model"], "daily_wape"
    ]
    interpretation = (
        f"{best_model['model']} had the lowest mean daily WAPE "
        f"({_number(best_model['daily_wape'])}) across "
        f"{backtest['origin'].nunique()} origins, ranging from "
        f"{_number(best_origin_range.min())} to {_number(best_origin_range.max())}; "
        f"the best baseline was {best_baseline['model']} "
        f"({_number(best_baseline['daily_wape'])})."
    )
    return section, interpretation


def _risk_section(risk: pd.DataFrame) -> tuple[str, str]:
    rows = [
        [
            str(row.model),
            _number(row.positive_rate * 100, 2) + "%",
            _number(row.alert_rate * 100, 2) + "%",
            _number(row.precision, 3),
            _number(row.recall, 3),
            _number(row.f1, 3),
            _number(row.pr_auc, 3),
        ]
        for row in risk.itertuples(index=False)
    ]
    section = "\n".join([
        "## Stock-out risk",
        "",
        _markdown_table(
            [
                "Model",
                "Positive rate",
                "Alert rate",
                "Precision",
                "Recall",
                "F1",
                "PR-AUC",
            ],
            rows,
        ),
    ])
    best = risk.loc[risk["pr_auc"].idxmax()]
    interpretation = (
        f"{best['model']} had the highest PR-AUC ({_number(best['pr_auc'])}) "
        f"with F1 {_number(best['f1'])} at an alert rate of "
        f"{_number(best['alert_rate'] * 100, 2)}%."
    )
    return section, interpretation


def _policy_section(
    policies: pd.DataFrame,
    by_cluster: pd.DataFrame,
    genes: pd.DataFrame,
) -> tuple[str, str]:
    metric_pairs = [
        ("fill_rate", "Fill rate", True),
        ("stockout_days", "Stock-out days", False),
        ("average_inventory", "Average inventory", False),
        ("holding_cost", "Holding cost", False),
        ("ordering_cost", "Ordering cost", False),
        ("penalty_cost", "Penalty cost", False),
        ("total_cost", "Total cost", False),
    ]
    rows = []
    for row in policies.itertuples(index=False):
        values = row._asdict()
        rows.append(
            [str(values["policy"])]
            + [
                _mean_std(
                    values[f"{key}_mean"],
                    values[f"{key}_std"],
                    percent=percent,
                )
                for key, _, percent in metric_pairs
            ]
        )
    section = "\n".join([
        "## Inventory policy",
        "",
        _markdown_table(
            ["Policy"] + [label for _, label, _ in metric_pairs],
            rows,
        ),
    ])

    best_policy = policies.loc[policies["total_cost_mean"].idxmin()]
    classical = policies.loc[policies["policy"] == "Classical"]
    if classical.empty:
        raise ValueError("policy_comparison.csv has no Classical policy row")
    classical_cost = float(classical.iloc[0]["total_cost_mean"])
    cost_delta_pct = (
        (classical_cost - float(best_policy["total_cost_mean"]))
        / classical_cost
        * 100
        if classical_cost
        else 0.0
    )

    cluster_cost_winners = by_cluster.loc[
        by_cluster.groupby("cluster_name", observed=True)["total_cost_mean"].idxmin()
    ]
    winner_counts = cluster_cost_winners["policy"].value_counts()
    most_cluster_wins = str(winner_counts.index[0])
    cluster_win_count = int(winner_counts.iloc[0])
    cluster_count = int(cluster_cost_winners["cluster_name"].nunique())
    gene_text = "; ".join(
        f"{row.cluster_name}: z={float(row.z):.2f}, q_days={float(row.q_days):.2f}"
        for row in genes.itertuples(index=False)
    )
    interpretation = (
        f"{best_policy['policy']} had the lowest overall mean total cost "
        f"({_number(best_policy['total_cost_mean'])}), {abs(cost_delta_pct):.2f}% "
        f"{'below' if cost_delta_pct >= 0 else 'above'} Classical; {most_cluster_wins} "
        f"was lowest-cost in {cluster_win_count} of {cluster_count} reported clusters. "
        f"Saved GA genes: {gene_text}."
    )
    return section, interpretation


def _save_forecast_figure(
    predictions: pd.DataFrame,
    prices: pd.DataFrame,
    figure_path: Path,
) -> None:
    revenue = predictions.merge(
        prices,
        on=["id", "d_num"],
        how="left",
        validate="one_to_one",
    )
    if revenue["sell_price"].isna().any():
        missing = int(revenue["sell_price"].isna().sum())
        raise ValueError(
            f"Saved M5 prices are missing for {missing} forecast rows; "
            "cannot rank revenue items"
        )
    item_revenue = (
        revenue.assign(actual_revenue=revenue["y_true"] * revenue["sell_price"])
        .groupby("id", as_index=False, observed=True)["actual_revenue"]
        .sum()
    )
    top_ids = item_revenue.nlargest(3, "actual_revenue")["id"].tolist()
    first_week = revenue.loc[
        revenue["horizon_week"].eq(1) & revenue["id"].isin(top_ids)
    ].copy()
    first_week["date"] = pd.to_datetime(first_week["date"])

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, item_id in zip(axes, top_ids):
        item = first_week.loc[first_week["id"] == item_id].sort_values("d_num")
        ax.fill_between(
            item["date"],
            item["q10"].to_numpy(dtype=float),
            item["q90"].to_numpy(dtype=float),
            alpha=0.2,
            label="Q10–Q90",
        )
        ax.plot(item["date"], item["y_true"], marker="o", label="Actual")
        ax.plot(item["date"], item["y_pred"], marker="o", label="Forecast")
        ax.set_title(f"{item_id} (test-window revenue: ${item_revenue.loc[item_revenue['id'] == item_id, 'actual_revenue'].iloc[0]:,.2f})")
        ax.set_ylabel("Units")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left", ncol=3)
    axes[-1].set_xlabel("Date")
    fig.suptitle("Week 1 forecast for the three highest-revenue items")
    fig.tight_layout()
    fig.savefig(figure_path, dpi=160)
    plt.close(fig)


def _save_policy_figures(
    policies: pd.DataFrame,
    breakdown_path: Path,
    scatter_path: Path,
) -> None:
    components = [
        ("holding_cost_mean", "Holding"),
        ("ordering_cost_mean", "Ordering"),
        ("penalty_cost_mean", "Stock-out penalty"),
    ]
    fig, ax = plt.subplots(figsize=(9, 6))
    bottom = np.zeros(len(policies), dtype=float)
    for column, label in components:
        values = policies[column].to_numpy(dtype=float)
        ax.bar(policies["policy"], values, bottom=bottom, label=label)
        bottom += values
    ax.set(
        title="Mean inventory policy cost breakdown",
        ylabel="Cost",
    )
    ax.tick_params(axis="x", rotation=15)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(breakdown_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.errorbar(
        policies["fill_rate_mean"],
        policies["total_cost_mean"],
        xerr=policies["fill_rate_std"].fillna(0),
        yerr=policies["total_cost_std"].fillna(0),
        fmt="o",
        capsize=4,
    )
    for row in policies.itertuples(index=False):
        ax.annotate(
            row.policy,
            (row.fill_rate_mean, row.total_cost_mean),
            xytext=(6, 5),
            textcoords="offset points",
        )
    ax.set(
        title="Fill rate vs total cost (mean ± std over seeds)",
        xlabel="Fill rate",
        ylabel="Total cost",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(scatter_path, dpi=160)
    plt.close(fig)


def _write_limitations(path: Path) -> None:
    path.write_text(
        "# Limitations\n\n"
        "- Inventory stock is simulated rather than observed.\n"
        "- The data covers one sampled store and department.\n"
        "- Lead-time distributions are borrowed from DataCo shipment records.\n"
        "- Costs are assumed: holding at 25% per year, $5 per order, and a "
        "30% stock-out margin penalty.\n"
        "- Policy evaluation uses a single 210-day window.\n",
        encoding="utf-8",
    )


def run_evaluation() -> list[Path]:
    config = load_config()
    processed_dir = PROJECT_ROOT / config["paths"]["processed"]
    tables_dir = PROJECT_ROOT / config["paths"]["outputs"] / "tables"
    figures_dir = PROJECT_ROOT / config["paths"]["outputs"] / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    forecast_metrics = _read_csv(
        tables_dir / "forecast_metrics.csv",
        {"model", "daily_wape", "rmse", "weekly_total_wape", "bias", "q10_q90_coverage"},
    )
    forecast_backtest = _read_csv(
        tables_dir / "forecast_backtest.csv",
        {"origin", "model", "daily_wape", "rmse"},
    )
    risk_metrics = _read_csv(
        tables_dir / "risk_metrics.csv",
        {"model", "positive_rate", "alert_rate", "precision", "recall", "f1", "pr_auc"},
    )
    policy_comparison = _read_csv(
        tables_dir / "policy_comparison.csv",
        {
            "policy",
            "fill_rate_mean",
            "fill_rate_std",
            "stockout_days_mean",
            "stockout_days_std",
            "average_inventory_mean",
            "average_inventory_std",
            "holding_cost_mean",
            "holding_cost_std",
            "ordering_cost_mean",
            "ordering_cost_std",
            "penalty_cost_mean",
            "penalty_cost_std",
            "total_cost_mean",
            "total_cost_std",
        },
    )
    policy_by_cluster = _read_csv(
        tables_dir / "policy_comparison_by_cluster.csv",
        {"policy", "cluster_name", "total_cost_mean"},
    )
    genes = _read_csv(
        tables_dir / "ga_best_policy.csv",
        {"cluster_name", "z", "q_days"},
    )
    forecast_path = processed_dir / "forecasts.parquet"
    if not forecast_path.is_file():
        raise FileNotFoundError(f"Required saved artifact is missing: {forecast_path}")
    predictions = pd.read_parquet(forecast_path)
    required_prediction_columns = {
        "id",
        "d_num",
        "date",
        "horizon_week",
        "y_true",
        "y_pred",
        "q10",
        "q90",
    }
    missing_predictions = required_prediction_columns.difference(predictions.columns)
    if missing_predictions:
        raise ValueError(
            f"{forecast_path} is missing columns: {sorted(missing_predictions)}"
        )

    price_path = processed_dir / "m5_sample.parquet"
    if not price_path.is_file():
        raise FileNotFoundError(
            f"Saved prices are needed to rank revenue items: {price_path}"
        )
    prices = pd.read_parquet(price_path, columns=["id", "d_num", "sell_price"])
    prices = prices.loc[
        prices["d_num"].between(predictions["d_num"].min(), predictions["d_num"].max())
    ].drop_duplicates(["id", "d_num"])

    forecast_section, forecast_interpretation = _forecast_section(
        forecast_metrics,
        forecast_backtest,
    )
    risk_section, risk_interpretation = _risk_section(risk_metrics)
    policy_section, policy_interpretation = _policy_section(
        policy_comparison,
        policy_by_cluster,
        genes,
    )
    results_path = tables_dir / "final_results.md"
    results_path.write_text(
        "# Final results\n\n"
        f"{forecast_section}\n\n"
        f"> Interpretation: {forecast_interpretation}\n\n"
        f"{risk_section}\n\n"
        f"> Interpretation: {risk_interpretation}\n\n"
        f"{policy_section}\n\n"
        f"> Interpretation: {policy_interpretation}\n",
        encoding="utf-8",
    )

    forecast_figure = figures_dir / "final_forecast_top_revenue.png"
    cost_figure = figures_dir / "final_policy_cost_breakdown.png"
    tradeoff_figure = figures_dir / "final_fill_rate_vs_cost.png"
    _save_forecast_figure(predictions, prices, forecast_figure)
    _save_policy_figures(policy_comparison, cost_figure, tradeoff_figure)

    limitations_path = tables_dir / "limitations.md"
    _write_limitations(limitations_path)
    produced = [
        results_path,
        limitations_path,
        forecast_figure,
        cost_figure,
        tradeoff_figure,
    ]
    for path in produced:
        LOGGER.info("Produced: %s", path.relative_to(PROJECT_ROOT))
    return produced


def main() -> None:
    run_evaluation()


if __name__ == "__main__":
    main()
