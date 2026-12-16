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
    )
    return figure


def _render_overview(
    forecast_metrics: pd.DataFrame,
    risk_metrics: pd.DataFrame,
    policies: pd.DataFrame,
    recommendations: pd.DataFrame,
) -> None:
    lgbm_wape = _metric_value(forecast_metrics, "LightGBM", "daily_wape")
    ma28_wape = _metric_value(forecast_metrics, "MA28", "daily_wape")
    hybrid_pr_auc = _metric_value(risk_metrics, "Hybrid fuzzy", "pr_auc")
    best_policy = policies.loc[policies["total_cost_mean"].idxmin()]
    classical = policies.loc[policies["policy"] == "Classical"].iloc[0]
    alert_rows = (
        recommendations["risk_label"].isin(["HIGH", "CRITICAL"])
        | recommendations["actions"].fillna("").str.contains(r"\bAlert\b", regex=True)
    )
    alert_count = int(alert_rows.sum())

    columns = st.columns(4)
    columns[0].metric(
        "LightGBM WAPE vs MA28",
        f"{lgbm_wape:.3f}",
        f"{ma28_wape - lgbm_wape:.3f} lower",
    )
    columns[1].metric("Hybrid fuzzy PR-AUC", f"{hybrid_pr_auc:.3f}")
    columns[2].metric(
        f"{best_policy['policy']} fill rate",
        f"{best_policy['fill_rate_mean']:.1%}",
        f"{best_policy['total_cost_mean'] - classical['total_cost_mean']:,.0f} cost vs Classical",
    )
    columns[3].metric("Alerts today", f"{alert_count:,}")
    st.caption(
        f"Best policy total cost: {best_policy['total_cost_mean']:,.2f}; "
        f"Classical total cost: {classical['total_cost_mean']:,.2f}."
    )


def _render_forecast(
    forecasts: pd.DataFrame,
) -> None:
    item_ids = sorted(forecasts["id"].astype(str).unique())
    item_id = st.selectbox("Forecast item", item_ids, key="forecast_item")
    frame = forecasts.loc[forecasts["id"].astype(str) == item_id]
    st.plotly_chart(_plot_forecast(frame), width="stretch")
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


def _render_risk(recommendations: pd.DataFrame) -> None:
    frame = recommendations.sort_values("risk_score", ascending=False).reset_index(drop=True)
    styled = frame.style.apply(_risk_style, axis=1)
    st.dataframe(styled, width="stretch", hide_index=True)

    item_ids = frame["id"].astype(str).tolist()
    selected_id = st.selectbox("Select an item for its Why? panel", item_ids, key="risk_item")
    item = frame.loc[frame["id"].astype(str) == selected_id].iloc[0]
    st.subheader(f"Why? — {selected_id}")
    st.write(
        f"Risk: **{item['risk_label']}** "
        f"({float(item['risk_score']):.1f}/100), "
        f"segment **{item['cluster_name']}**, ABC **{item['abc']}**, "
        f"XYZ **{item['xyz']}**."
    )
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
    with st.expander("Saved KB trace and actions", expanded=True):
        st.markdown("**Fired rules**")
        if fired_rules:
            for rule in fired_rules:
                st.markdown(f"- {rule}")
        else:
            st.write("No fired-rule trace was saved for this item.")
        st.markdown("**Recommended actions**")
        if actions:
            for action in actions:
                st.markdown(f"- {action}")
        else:
            st.write("No actions were saved for this item.")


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
    st.dataframe(reorder[columns], width="stretch", hide_index=True)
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
    cluster_name = st.selectbox("Cluster", options, key="whatif_cluster")
    col1, col2 = st.columns(2)
    with col1:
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
    with col2:
        demand_spike = st.slider(
            "Demand spike (%)",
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
    with st.spinner("Running cached policy-evaluation simulations..."):
        default, scenario, elapsed = _run_what_if(
            cluster_name,
            lead_multiplier,
            service_level,
            demand_spike,
            extra_delay,
        )
    st.caption(f"Simulation computation time: {elapsed:.2f} seconds")
    comparison = pd.DataFrame(
        [
            {"Scenario": "Default", **default},
            {"Scenario": "What-if", **scenario},
        ]
    ).set_index("Scenario")
    st.dataframe(
        comparison.style.format({
            "fill_rate": "{:.2%}",
            "stockout_days": "{:,.0f}",
            "total_cost": "{:,.2f}",
        }),
        width="stretch",
    )
    st.caption("The default row uses the same selected cluster and seed as the what-if run.")


def _render_policies(policies: pd.DataFrame) -> None:
    display = policies.copy()
    display["fill_rate_mean"] = display["fill_rate_mean"].map(lambda value: f"{value:.2%}")
    display["total_cost_mean"] = display["total_cost_mean"].map(lambda value: f"{value:,.2f}")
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
    for index in range(0, len(figures), 2):
        columns = st.columns(2)
        for column, (filename, caption) in zip(columns, figures[index:index + 2]):
            with column:
                st.image(load_figure(filename), caption=caption, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Inventory AI Dashboard",
        page_icon="📦",
        layout="wide",
    )
    st.title("Inventory AI — Forecast, Risk & Replenishment")
    st.caption("Dashboard reads saved outputs; only What-if invokes the simulator.")

    forecast_metrics = load_table("forecast_metrics.csv")
    risk_metrics = load_table("risk_metrics.csv")
    policies = load_table("policy_comparison.csv")
    recommendations = load_table("kb_recommendations.csv")
    forecasts = load_processed_parquet("forecasts.parquet")
    segments = load_processed_parquet("segments.parquet")
    profiles = load_table("segment_profiles.csv")
    policy = load_table("classical_policy.csv")
    daily = load_processed_parquet("classical_simulation_daily.parquet")

    tabs = st.tabs([
        "Overview",
        "Forecast",
        "Risk & alerts",
        "Reorder list",
        "What-if",
        "Policies",
        "Segments",
        "EDA",
    ])
    with tabs[0]:
        _render_overview(forecast_metrics, risk_metrics, policies, recommendations)
    with tabs[1]:
        _render_forecast(forecasts)
    with tabs[2]:
        _render_risk(recommendations)
    with tabs[3]:
        _render_reorder_list(recommendations, policy, daily)
    with tabs[4]:
        _render_what_if()
    with tabs[5]:
        _render_policies(policies)
    with tabs[6]:
        _render_segments(segments, profiles)
    with tabs[7]:
        _render_eda()


if __name__ == "__main__":
    main()
