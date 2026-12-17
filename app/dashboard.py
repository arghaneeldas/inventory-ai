"""Streamlit dashboard built from saved project artifacts."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_config
from src.simulator import simulate


CONFIG = load_config()
TABLES_DIR = PROJECT_ROOT / CONFIG["paths"]["outputs"] / "tables"
FIGURES_DIR = PROJECT_ROOT / CONFIG["paths"]["outputs"] / "figures"
PROCESSED_DIR = PROJECT_ROOT / CONFIG["paths"]["processed"]


@st.cache_data(show_spinner=False)
def load_table(filename: str) -> pd.DataFrame:
    path = TABLES_DIR / filename
    if path.parent != TABLES_DIR or not path.is_file():
        raise FileNotFoundError(f"Saved output table is missing: {path}")
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_processed_parquet(filename: str) -> pd.DataFrame:
    path = PROCESSED_DIR / filename
    if path.parent != PROCESSED_DIR or not path.is_file():
        raise FileNotFoundError(f"Saved processed artifact is missing: {path}")
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_figure(filename: str) -> bytes:
    path = FIGURES_DIR / filename
    if path.parent != FIGURES_DIR or not path.is_file():
        raise FileNotFoundError(f"Saved figure is missing: {path}")
    return path.read_bytes()


def _metric_value(frame: pd.DataFrame, model: str, column: str) -> float:
    matching = frame.loc[frame["model"] == model, column]
    if matching.empty:
        raise ValueError(f"No {model!r} row found for metric {column!r}")
    return float(matching.iloc[0])


def _policy_value(frame: pd.DataFrame, policy: str, column: str) -> float:
    matching = frame.loc[frame["policy"] == policy, column]
    if matching.empty:
        raise ValueError(f"No {policy!r} row found for metric {column!r}")
    return float(matching.iloc[0])


def _plot_forecast(forecast: pd.DataFrame) -> go.Figure:
    frame = forecast.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("d_num")
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=frame["date"],
        y=frame["q90"],
        mode="lines",
        line={"width": 0},
        showlegend=False,
        hoverinfo="skip",
    ))
    figure.add_trace(go.Scatter(
        x=frame["date"],
        y=frame["q10"],
        mode="lines",
        line={"width": 0},
        fill="tonexty",
        fillcolor="rgba(31, 119, 180, 0.18)",
        name="Q10–Q90",
        hoverinfo="skip",
    ))
    figure.add_trace(go.Scatter(
        x=frame["date"],
        y=frame["y_true"],
        mode="lines+markers",
        name="Actual",
        line={"color": "#2ca02c"},
    ))
    figure.add_trace(go.Scatter(
        x=frame["date"],
        y=frame["y_pred"],
        mode="lines+markers",
        name="Forecast",
        line={"color": "#1f77b4"},
    ))
    figure.update_layout(
        title=f"Actual vs forecast: {frame['id'].iloc[0]}",
        xaxis_title="Date",
        yaxis_title="Sales",
        hovermode="x unified",
        legend={"orientation": "h", "y": 1.12},
        template="plotly_white",
        paper_bgcolor="white",
        plot_bgcolor="white",
        font={"color": "#344054", "family": "Inter, sans-serif"},
        margin={"l": 16, "r": 16, "t": 64, "b": 16},
    )
    return figure


def _apply_dashboard_style() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: #f3f6fa;
            color: #172033;
        }
        .block-container {
            max-width: 1600px;
            padding: 2rem 2.5rem 3rem;
        }
        section[data-testid="stSidebar"] {
            background: #0c152a;
            border-right: 1px solid #1e2a41;
        }
        section[data-testid="stSidebar"] > div {
            background: #0c152a;
        }
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #a9b5ca;
        }
        .dashboard-brand {
            display: flex;
            align-items: center;
            gap: 12px;
            margin: 0.3rem 0 2rem;
            color: #f8fafc;
            font-weight: 700;
            font-size: 1.05rem;
        }
        .dashboard-brand-mark {
            display: grid;
            place-items: center;
            width: 38px;
            height: 38px;
            border-radius: 11px;
            color: white;
            background: linear-gradient(135deg, #536dfe, #8b5cf6);
            font-size: 0.85rem;
        }
        .dashboard-brand small {
            display: block;
            margin-top: 2px;
            color: #98a6bf;
            font-size: 0.69rem;
            font-weight: 400;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label {
            padding: 0.55rem 0.7rem;
            border-radius: 9px;
            color: #c3ccdc;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
            background: #4338ca;
            color: white;
        }
        section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
            background: #1b2942;
            color: white;
        }
        .dashboard-nav-label {
            margin: 0 0 0.45rem 0.65rem;
            color: #71809a;
            font-size: 0.66rem;
            font-weight: 700;
            letter-spacing: 0.12em;
        }
        .dashboard-header {
            margin-bottom: 1.35rem;
        }
        .dashboard-header h1 {
            margin: 0;
            color: #172033;
            font-size: 1.8rem;
            font-weight: 700;
            letter-spacing: -0.035em;
        }
        .dashboard-header p {
            margin: 0.35rem 0 0;
            color: #667085;
            font-size: 0.92rem;
        }
        [data-testid="stMetric"] {
            height: 100%;
            padding: 1rem 1.1rem;
            border: 1px solid #e7ecf3;
            border-radius: 12px;
            background: white;
            box-shadow: 0 2px 8px rgba(16, 24, 40, 0.035);
        }
        [data-testid="stMetricLabel"] {
            color: #667085;
        }
        [data-testid="stMetricValue"] {
            color: #172033;
        }
        [data-testid="stPlotlyChart"],
        [data-testid="stImage"] {
            border-radius: 12px;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #e7ecf3;
            border-radius: 11px;
            overflow: hidden;
        }
        div.stButton > button,
        div.stDownloadButton > button {
            border: 0;
            border-radius: 8px;
            background: #4f46e5;
            color: white;
            font-weight: 600;
        }
        div.stButton > button:hover,
        div.stDownloadButton > button:hover {
            border: 0;
            background: #4338ca;
            color: white;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_overview(
    forecast_metrics: pd.DataFrame,
    policies: pd.DataFrame,
    recommendations: pd.DataFrame,
    forecasts: pd.DataFrame,
) -> None:
    lgbm_wape = _metric_value(forecast_metrics, "LightGBM", "daily_wape")
    ma28_wape = _metric_value(forecast_metrics, "MA28", "daily_wape")
    classical = policies.loc[policies["policy"] == "Classical"].iloc[0]
    best_cost_policy = policies.loc[policies["total_cost_mean"].idxmin()]
    best_fill_policy = policies.loc[policies["fill_rate_mean"].idxmax()]
    critical_count = int(recommendations["risk_label"].eq("CRITICAL").sum())
    high_count = int(recommendations["risk_label"].eq("HIGH").sum())
    alert_rows = (
        recommendations["risk_label"].isin(["HIGH", "CRITICAL"])
        | recommendations["actions"].fillna("").str.contains(r"\bAlert\b", regex=True)
    )

    st.subheader("Store inventory snapshot")
    columns = st.columns(4)
    columns[0].metric(
        "Forecast error",
        f"{lgbm_wape:.1%}",
        help="Total absolute error divided by total demand. Lower is better.",
    )
    columns[2].metric(
        f"{best_fill_policy['policy']} fill rate",
        f"{best_fill_policy['fill_rate_mean']:.1%}",
        f"{best_fill_policy['fill_rate_mean'] - classical['fill_rate_mean']:+.1%} vs Classical",
    )
    columns[1].metric(
        f"{best_cost_policy['policy']} total cost",
        f"${best_cost_policy['total_cost_mean']:,.0f}",
        f"{(best_cost_policy['total_cost_mean'] / classical['total_cost_mean'] - 1):+.1%} vs Classical",
        delta_color="inverse",
    )
    columns[3].metric(
        "Critical stock-out alerts",
        f"{critical_count:,}",
        f"{high_count:,} additional high-risk items",
        delta_color="inverse",
    )
    st.caption(
        "Inventory and policy outcomes are simulated from the CA_1 / FOODS_3 sample; "
        "they are not live or observed on-hand stock."
    )

    top_alerts = recommendations.loc[alert_rows].sort_values(
        "risk_score", ascending=False
    )
    if not top_alerts.empty:
        highest = top_alerts.iloc[0]
        actions = [
            action.strip()
            for action in str(highest["actions"]).split(";")
            if action.strip()
        ]
        next_action = ", ".join(actions) if actions else "Review item risk"
        st.info(
            f"Highest priority: **{highest['id']}** is rated "
            f"**{highest['risk_label']}** ({float(highest['risk_score']):.1f}/100). "
            f"Recommended action: {next_action}."
        )

    forecast_ids = set(forecasts["id"].astype(str))
    default_item = next(
        (item_id for item_id in top_alerts["id"].astype(str) if item_id in forecast_ids),
        sorted(forecast_ids)[0],
    )
    forecast_items = sorted(forecast_ids)
    forecast_col, alert_col = st.columns([1.7, 1])
    with forecast_col, st.container(border=True):
        st.subheader("Demand forecast")
        item_id = st.selectbox(
            "Store item",
            forecast_items,
            index=forecast_items.index(default_item),
            key="overview_forecast_item",
        )
        item_forecast = forecasts.loc[forecasts["id"].astype(str) == item_id]
        st.plotly_chart(_plot_forecast(item_forecast), width="stretch")
    with alert_col, st.container(border=True):
        st.subheader("Priority stock-out alerts")
        alert_columns = ["id", "risk_label", "actions"]
        st.dataframe(
            top_alerts[alert_columns].head(5).set_axis(["Item", "Risk", "Action"], axis=1),
            width="stretch",
            hide_index=True,
        )
        st.caption(
            f"{critical_count:,} critical and {high_count:,} high-risk items "
            "have saved recommendations."
        )


def _render_forecast(
    forecasts: pd.DataFrame,
    forecast_metrics: pd.DataFrame,
) -> None:
    item_ids = sorted(forecasts["id"].astype(str).unique())
    item_id = st.selectbox("Forecast item", item_ids, key="forecast_item")
    frame = forecasts.loc[forecasts["id"].astype(str) == item_id]
    left, right = st.columns(2)
    left.metric("Forecast units", f"{frame.y_pred.sum():,.0f}")
    right.metric("Actual units", f"{frame.y_true.sum():,.0f}")
    st.caption("Totals cover the dates shown. The shaded band shows the forecast range.")
    st.plotly_chart(_plot_forecast(frame), width="stretch")

    with st.expander("Model scores and forecast drivers"):
        st.dataframe(
            forecast_metrics.style.format({
                "daily_wape": "{:.3f}",
                "rmse": "{:.3f}",
                "weekly_total_wape": "{:.3f}",
                "bias": "{:.3f}",
                "q10_q90_coverage": "{:.1%}",
            }),
            width="stretch",
            hide_index=True,
        )
        importance_col, shap_col = st.columns(2)
        with importance_col:
            st.subheader("Feature importance")
            st.image(load_figure("feature_importance.png"), width="stretch")
        with shap_col:
            st.subheader("SHAP summary")
            st.image(load_figure("shap_summary.png"), width="stretch")



def _risk_style(row: pd.Series) -> list[str]:
    colors = {
        "LOW": ("#e6f4ea", "#155724"),
        "MEDIUM": ("#fff3cd", "#856404"),
        "HIGH": ("#f8d7da", "#721c24"),
        "CRITICAL": ("#721c24", "#ffffff"),
    }
    background, foreground = colors.get(
        str(row.get("risk_label", "")).upper(),
        ("#ffffff", "#212529"),
    )
    return [
        f"background-color: {background}; color: {foreground}"
        for _ in row
    ]


def _render_risk(
    recommendations: pd.DataFrame,
    risk_metrics: pd.DataFrame,
) -> None:

    st.subheader("Item risk and recommended action")
    st.caption("Linear regression estimates the risk of running out in the next 7 days. Scores are on a 0–100 scale, not calibrated probabilities.")
    frame = recommendations.sort_values("risk_score", ascending=False).reset_index(drop=True)
    simple = frame[["id", "risk_label", "risk_score", "actions"]]
    styled = simple.style.apply(_risk_style, axis=1).format({"risk_score": "{:.1f}"})
    st.dataframe(styled, width="stretch", hide_index=True, height=290,
                 column_config={"id": "Item", "risk_label": "Risk", "risk_score": "Score / 100", "actions": "Action"})

    item_ids = frame["id"].astype(str).tolist()
    selected_id = st.selectbox("Review an item", item_ids, key="risk_item")
    item = frame.loc[frame["id"].astype(str) == selected_id].iloc[0]
    st.write(f"**{item['risk_label']}** risk · {float(item['risk_score']):.1f}/100 · {item['cluster_name']}")
    fired_rules = [
        rule.strip()
        for rule in str(item["fired_rules"]).split(";")
        if rule.strip()
    ]
    actions = [
        action.strip()
        for action in str(item["actions"]).split(";")
        if action.strip()
    ]
    if actions:
        st.info(" · ".join(actions))
    with st.expander("Why was this item flagged?"):
        st.markdown("**Rules that matched**")
        if fired_rules:
            for rule in fired_rules:
                st.markdown(f"- {rule}")
        else:
            st.write("No fired-rule trace was saved for this item.")
    with st.expander("Alert model performance"):
        model_columns = ["model", "alert_rate", "precision", "recall", "f1", "pr_auc"]
        st.dataframe(
            risk_metrics[model_columns].style.format({
                "alert_rate": "{:.1%}",
                "precision": "{:.3f}",
                "recall": "{:.3f}",
                "f1": "{:.3f}",
                "pr_auc": "{:.3f}",
            }),
            width="stretch",
            hide_index=True,
        )


def _render_reorder_list(
    recommendations: pd.DataFrame,
    policy: pd.DataFrame,
    daily: pd.DataFrame,
) -> None:
    actions = recommendations["actions"].fillna("")
    mask = actions.str.contains(r"\b(?:Alert|Expedite|Reorder)\b", regex=True)
    reorder = recommendations.loc[mask].copy()
    current_stock = (
        daily.sort_values("d_num")
        .drop_duplicates("id", keep="last")[["id", "d_num", "on_hand"]]
        .rename(columns={"on_hand": "current_stock", "d_num": "as_of_day"})
    )
    reorder = reorder.merge(
        policy[["id", "ROP", "Q"]],
        on="id",
        how="left",
        validate="one_to_one",
    ).merge(current_stock, on="id", how="left", validate="one_to_one")
    reorder["recommended_action"] = reorder["actions"]
    reorder = reorder.sort_values("risk_score", ascending=False)
    columns = [
        "id",
        "risk_score",
        "risk_label",
        "current_stock",
        "ROP",
        "Q",
        "recommended_action",
    ]
    simple = reorder[["id", "risk_label", "current_stock", "ROP", "Q", "recommended_action"]].copy()
    simple.columns = ["Item", "Risk", "Stock", "Reorder at", "Order size", "Action"]
    st.caption("Simulated units. Review the suggested order size when stock reaches the reorder level.")
    st.dataframe(simple.round(1), width="stretch", hide_index=True)
    csv = reorder[columns].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download reorder list CSV",
        data=csv,
        file_name="reorder_recommendations.csv",
        mime="text/csv",
    )


def _selected_policy(
    policy: pd.DataFrame,
    segments: pd.DataFrame,
    cluster_name: str,
    service_level: float,
    default_service_level: float,
) -> pd.DataFrame:
    segment_map = segments.set_index("id")["cluster"]
    profile_names = (
        load_table("segment_profiles.csv")
        .set_index("cluster")["cluster_name"]
        .to_dict()
    )
    item_cluster_names = segment_map.map(profile_names).fillna("Unsegmented")
    selected = policy.copy()
    if cluster_name != "All clusters":
        ids = item_cluster_names.loc[
            item_cluster_names == cluster_name
        ].index
        selected = selected.loc[selected["id"].isin(ids)]
    if selected.empty:
        raise ValueError(f"No policy rows found for cluster {cluster_name!r}")

    base_z = NormalDist().inv_cdf(default_service_level)
    requested_z = NormalDist().inv_cdf(service_level)
    if base_z <= 0:
        raise ValueError("Default service level must be greater than 0.5")
    selected = selected.copy()
    selected["SS"] = selected["SS"] * requested_z / base_z
    selected["ROP"] = selected["d_bar"] * selected["L"] + selected["SS"]
    return selected


def _simulation_total(summary: pd.DataFrame) -> dict[str, float]:
    total = summary.loc[summary["id"] == "TOTAL"]
    if len(total) != 1:
        raise ValueError("Simulator summary must contain exactly one TOTAL row")
    row = total.iloc[0]
    return {
        "fill_rate": float(row["fill_rate"]),
        "stockout_days": float(row["stockout_days"]),
        "total_cost": float(row["total_cost"]),
    }


@st.cache_data(show_spinner=False)
def _run_what_if(
    cluster_name: str,
    lead_time_multiplier: float,
    service_level: float,
    demand_spike_pct: float,
    extra_delay_days: int,
) -> tuple[dict[str, float], dict[str, float], float]:
    started = time.perf_counter()
    demand = load_processed_parquet("m5_sample.parquet")
    base_policy = load_table("classical_policy.csv")
    segments = load_processed_parquet("segments.parquet")
    simulation_history = load_processed_parquet(
        "classical_simulation_daily.parquet"
    )
    window = tuple(int(day) for day in CONFIG["split"]["policy_eval"])
    default_service = float(CONFIG["inventory"]["target_service_level"])
    selected_ids = _selected_policy(
        base_policy,
        segments,
        cluster_name,
        service_level,
        default_service,
    )
    default_policy = _selected_policy(
        base_policy,
        segments,
        cluster_name,
        default_service,
        default_service,
    )
    required_ids = set(selected_ids["id"].astype(str))
    demand = demand.loc[
        demand["id"].astype(str).isin(required_ids)
        & demand["d_num"].between(window[0] - 28, window[1])
    ]
    lead_time_samples = simulation_history.dropna(
        subset=["lead_time", "shipping_mode"]
    )
    shipping_data = lead_time_samples[
        ["shipping_mode", "lead_time"]
    ].rename(columns={
        "shipping_mode": "Shipping Mode",
        "lead_time": "Days for shipping (real)",
    })
    shipping_data["Days for shipping (real)"] = shipping_data[
        "Days for shipping (real)"
    ].astype(int)
    item_shipping_modes = (
        simulation_history[["id", "shipping_mode"]]
        .dropna(subset=["shipping_mode"])
        .drop_duplicates("id", keep="last")
        .set_index("id")["shipping_mode"]
        .astype(str)
        .to_dict()
    )
    if not required_ids.issubset(item_shipping_modes):
        raise ValueError("Saved simulation history is missing shipping modes")

    default_daily, default_summary = simulate(
        default_policy,
        demand,
        window,
        np.random.default_rng(42),
        config=CONFIG,
        shipping_data=shipping_data,
        item_shipping_modes=item_shipping_modes,
    )
    scenario_daily, scenario_summary = simulate(
        selected_ids,
        demand,
        window,
        np.random.default_rng(42),
        lead_time_multiplier=lead_time_multiplier,
        demand_spike_pct=demand_spike_pct,
        extra_supplier_delay_days=extra_delay_days,
        config=CONFIG,
        shipping_data=shipping_data,
        item_shipping_modes=item_shipping_modes,
    )
    del default_daily, scenario_daily
    return (
        _simulation_total(default_summary),
        _simulation_total(scenario_summary),
        time.perf_counter() - started,
    )


def _render_what_if() -> None:
    profiles = load_table("segment_profiles.csv")
    cluster_names = sorted(profiles["cluster_name"].astype(str).unique())
    options = ["All clusters", "Unsegmented", *cluster_names]
    cluster_name = st.selectbox("Product group", options, key="whatif_cluster")

    with st.expander("Advanced supplier and service settings"):
        lead_multiplier = st.slider(
            "Lead-time multiplier",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
        )
        service_level = st.slider(
            "Service level",
            min_value=0.85,
            max_value=0.99,
            value=float(CONFIG["inventory"]["target_service_level"]),
            step=0.01,
        )
    with st.container():
        demand_spike = st.slider(
            "Demand change (%)",
            min_value=-30,
            max_value=50,
            value=0,
            step=1,
        )
        extra_delay = st.slider(
            "Extra supplier delay (days)",
            min_value=0,
            max_value=5,
            value=0,
            step=1,
        )
    with st.spinner("Comparing scenarios..."):
        default, scenario, elapsed = _run_what_if(
            cluster_name,
            lead_multiplier,
            service_level,
            demand_spike,
            extra_delay,
        )

    comparison = pd.DataFrame(
        [
            {"Scenario": "Default", **default},
            {"Scenario": "What-if", **scenario},
        ]
    ).set_index("Scenario")
    comparison["fill_rate"] = comparison["fill_rate"].map("{:.1%}".format)
    comparison["total_cost"] = comparison["total_cost"].map("${:,.2f}".format)
    st.dataframe(comparison.rename(columns={"fill_rate": "Demand met", "stockout_days": "Item-days out of stock", "total_cost": "Cost"}), width="stretch")
    st.caption("Both rows use the same product group. Compare cost and the share of demand met.")


def _render_policies(policies: pd.DataFrame) -> None:
    display = policies.copy()
    display["fill_rate_mean"] = display["fill_rate_mean"].map(lambda value: f"{value:.2%}")
    display["total_cost_mean"] = display["total_cost_mean"].map(lambda value: f"{value:,.2f}")
    summary = display[["policy", "fill_rate_mean", "total_cost_mean"]].copy()
    summary.columns = ["Ordering method", "Demand met", "Total cost ($)"]
    st.dataframe(summary, hide_index=True, width="stretch")
    cheapest = policies.loc[policies.total_cost_mean.idxmin()]
    st.info(f"{cheapest.policy} had the lowest simulated cost and met {cheapest.fill_rate_mean:.1%} of demand.")
    with st.expander("Detailed costs and optimization charts"):
        st.dataframe(display, width="stretch", hide_index=True)
        for image_name, caption in [
            ("final_policy_cost_breakdown.png", "Cost breakdown"),
            ("final_fill_rate_vs_cost.png", "Fill rate vs total cost"),
            ("ga_convergence.png", "GA convergence"),
        ]:
            st.image(load_figure(image_name), caption=caption, width="stretch")



def _render_segments(
    segments: pd.DataFrame,
    profiles: pd.DataFrame,
) -> None:
    summary = profiles[["cluster_name", "item_count", "mean_daily_demand", "pct_zero_days"]].copy()
    summary["pct_zero_days"] = summary["pct_zero_days"].map("{:.0%}".format)
    summary.columns = ["Group", "Items", "Daily units per item", "Days without sales"]
    st.dataframe(summary.round(2), hide_index=True, width="stretch")
    st.caption("Groups with more days without sales may need smaller, less frequent orders.")
    with st.expander("Detailed group statistics and charts"):
        left, right = st.columns(2)
        with left:
            st.image(
                load_figure("segment_clusters_pca.png"),
                caption="PCA clusters",
                width="stretch",
            )
        with right:
            st.image(
                load_figure("abc_xyz_heatmap.png"),
                caption="ABC × XYZ item counts",
                width="stretch",
            )
        st.subheader("Cluster profiles")
        st.dataframe(profiles, width="stretch", hide_index=True)
        st.caption(f"Segment assignments available for {segments['id'].nunique():,} items.")



def _render_eda() -> None:
    figures = [
        ("total_daily_sales.png", "Daily sales"),
        ("seasonality.png", "Seasonality"),
        ("events_snap.png", "Events and SNAP"),
        ("zero_sales_distribution.png", "Intermittency"),
        ("seasonal_decomposition.png", "Seasonal decomposition"),
        ("acf_pacf.png", "ACF / PACF"),
        ("daily_sales_anomalies.png", "Sales anomalies"),
        ("dataco_late_delivery.png", "DataCo late delivery"),
        ("dataco_shipping_days.png", "DataCo shipping days"),
        ("price_demand_FOODS_3_001.png", "Price vs demand — item 001"),
        ("price_demand_FOODS_3_002.png", "Price vs demand — item 002"),
        ("price_demand_FOODS_3_003.png", "Price vs demand — item 003"),
        ("price_demand_FOODS_3_004.png", "Price vs demand — item 004"),
        ("price_demand_FOODS_3_005.png", "Price vs demand — item 005"),
        ("price_demand_FOODS_3_006.png", "Price vs demand — item 006"),
    ]
    charts = {caption: filename for filename, caption in figures}
    choice = st.selectbox("Choose a chart", list(charts))
    st.image(load_figure(charts[choice]), caption=choice, width="stretch")


SHOP_DATA = Path(__file__).resolve().parents[1] / "data/raw/dataco/DataCoSupplyChainDataset.csv"
FIELDS = ["Order Id", "Product Name", "Order Item Quantity", "Delivery Status",
          "Days for shipping (real)", "Days for shipment (scheduled)"]


@st.cache_data
def load_sales(source, modified):
    return pd.read_csv(source, encoding="latin1", usecols=FIELDS)


def _render_shop():
    with st.expander("Choose a DataCo CSV", expanded=not SHOP_DATA.exists()):
        upload = st.file_uploader("DataCoSupplyChainDataset.csv", type="csv")
    selected_file = upload.getvalue() if upload else None
    if selected_file != st.session_state.get("chat_file"):
        st.session_state.pop("shop_messages", None)
    st.session_state["chat_file"] = selected_file
    if not upload and not SHOP_DATA.exists():
        return
    try:
        data = load_sales(upload, None) if upload else load_sales(SHOP_DATA, SHOP_DATA.stat().st_mtime)
    except ValueError:
        st.error("Use the original DataCo CSV with its column headings.")
        return

    items = data[data["Delivery Status"] != "Shipping canceled"]
    if items.empty:
        st.info("No non-cancelled orders found.")
        return

    # Count each order once, even when it contains several products.
    orders = items.drop_duplicates("Order Id")
    delay = orders["Days for shipping (real)"] - orders["Days for shipment (scheduled)"]
    units = items.groupby("Product Name")["Order Item Quantity"].sum().sort_values(ascending=False)

    a, b, c = st.columns(3)
    a.metric("Orders", f"{len(orders):,}")
    b.metric("Units shipped", f"{units.sum():,}")
    c.metric("Late orders", f"{(delay > 0).sum():,}")
    st.caption("Cancelled orders are excluded. Late orders took longer than scheduled.")
    with st.expander("Review late orders"):
        late = orders[["Order Id"]].assign(**{"Days late": delay})
        st.dataframe(late[delay > 0].sort_values("Days late", ascending=False), hide_index=True)

    st.subheader("Top five products by units shipped")
    st.dataframe(units.head(5).to_frame("Units shipped").rename_axis("Product"))

    st.subheader("How much should I order?")
    st.caption("Enter your own stock counts. The dataset has no live stock levels.")
    product = st.selectbox("Product", units.index)
    st.write(f"{units[product]:,} units shipped in the dataset.")
    left, right = st.columns(2)
    stock = left.number_input("In stock", min_value=0, value=None, step=1, key="stock-" + product)
    target = right.number_input("Target stock", min_value=0, value=None, step=1, key="target-" + product)
    if stock is not None and target is not None:
        if target > stock:
            st.success(f"Order {target - stock:,} more units of {product}.")
        else:
            st.success("You have enough stock.")



def main() -> None:
    st.set_page_config(
        page_title="Inventory AI Dashboard",
        page_icon="📦",
        layout="wide",
    )
    _apply_dashboard_style()

    sections = {
        "Overview": (
            "Inventory Control Tower",
            "Forecast performance, stock-out risk, and replenishment outcomes at a glance.",
        ),
        "AI Chat": (
            "Inventory Assistant",
            "Ask about your shop or calculate a restock quantity.",
        ),
        "Shop Supply": (
            "Shop Supply",
            "Review orders, check delivery delays and plan restocking using DataCo sales.",
        ),
        "Demand Forecast": (
            "Demand Forecast",
            "Compare predicted demand with actual sales for one item.",
        ),
        "Stock Alerts": (
            "Stock Alerts",
            "Check which items could run out and what to do next.",
        ),
        "Reorder Planner": (
            "Reorder Planner",
            "Prioritize replenishment actions and export a ready-to-review reorder list.",
        ),
        "What-if Simulator": (
            "What-if Simulator",
            "Test how demand, service-level, and supplier-delay changes affect inventory.",
        ),
        "Compare Plans": (
            "Compare Plans",
            "Compare how much each ordering plan costs and how much demand it meets.",
        ),
        "Product Groups": (
            "Product Groups",
            "See which products sell regularly and which sell occasionally.",
        ),
        "Data Explorer": (
            "Data Explorer",
            "Browse saved demand, seasonality, shipping, and anomaly analysis.",
        ),
    }
    st.sidebar.markdown(
        """
        <div class="dashboard-brand">
            <div class="dashboard-brand-mark">IA</div>
            <div>Inventory AI<small>Inventory Control Tower</small></div>
        </div>
        <div class="dashboard-nav-label">WORKSPACE</div>
        """,
        unsafe_allow_html=True,
    )
    selected_section = st.sidebar.radio(
        "Workspace",
        list(sections),
        label_visibility="collapsed",
    )
    st.sidebar.markdown("---")
    if selected_section == "AI Chat":
        st.sidebar.caption("Local chat · No API key required")
    elif selected_section == "Shop Supply":
        st.sidebar.caption("DataCo · Order history")
    else:
        st.sidebar.caption("SAVED PROJECT DATA")
        st.sidebar.markdown("●  Forecasts, risk scores & policies")
        st.sidebar.caption("Sample: CA_1 · FOODS_3")
    title, description = sections[selected_section]
    st.markdown(
        f'<div class="dashboard-header"><h1>{title}</h1><p>{description}</p></div>',
        unsafe_allow_html=True,
    )

    if selected_section == "Shop Supply":
        _render_shop()
        return
    if selected_section == "AI Chat":
        from io import BytesIO
        from src.shop_chat import render_chat

        def chat_sales():
            upload = st.session_state.get("chat_file")
            try:
                if upload is not None:
                    return load_sales(BytesIO(upload), None)
                return load_sales(SHOP_DATA, SHOP_DATA.stat().st_mtime)
            except (OSError, ValueError):
                return None

        render_chat(chat_sales, load_table)
        return

    forecast_metrics = load_table("forecast_metrics.csv")
    risk_metrics = load_table("risk_metrics.csv")
    policies = load_table("policy_comparison.csv")
    recommendations = load_table("kb_recommendations.csv")
    forecasts = load_processed_parquet("forecasts.parquet")
    segments = load_processed_parquet("segments.parquet")
    profiles = load_table("segment_profiles.csv")
    policy = load_table("classical_policy.csv")
    daily = load_processed_parquet("classical_simulation_daily.parquet")

    if selected_section == "Overview":
        _render_overview(
            forecast_metrics,
            policies,
            recommendations,
            forecasts,
        )
    elif selected_section == "Demand Forecast":
        _render_forecast(forecasts, forecast_metrics)
    elif selected_section == "Stock Alerts":
        _render_risk(recommendations, risk_metrics)
    elif selected_section == "Reorder Planner":
        _render_reorder_list(recommendations, policy, daily)
    elif selected_section == "What-if Simulator":
        _render_what_if()
    elif selected_section == "Compare Plans":
        _render_policies(policies)
    elif selected_section == "Product Groups":
        _render_segments(segments, profiles)
    else:
        _render_eda()


if __name__ == "__main__":
    main()
