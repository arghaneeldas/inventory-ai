"""Run the inventory analytics pipeline, skipping steps with saved outputs."""

import argparse
import logging
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from src.config import PROJECT_ROOT, load_config


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineStep:
    name: str
    module: str
    outputs: tuple[str, ...]


def build_pipeline(config: dict) -> tuple[PipelineStep, ...]:
    processed = config["paths"]["processed"]
    outputs = config["paths"]["outputs"]
    tables = f"{outputs}/tables"
    figures = f"{outputs}/figures"
    models = f"{outputs}/models"

    origin = int(config["forecast"]["backtest_origins"][-1])
    weeks = sorted({
        int(shift) // 7
        for shift in config["forecast"]["horizon_shifts"]
    })
    model_outputs = [
        f"{models}/lgbm_tweedie_origin_{origin}_week_{week}.joblib"
        for week in weeks
    ]
    for quantile in config["forecast"]["quantiles"]:
        quantile_label = str(quantile).replace(".", "")
        model_outputs.extend(
            f"{models}/lgbm_quantile_{quantile_label}_origin_{origin}_week_{week}.joblib"
            for week in weeks
        )

    eda_figures = [
        "total_daily_sales.png",
        "seasonality.png",
        "events_snap.png",
        "zero_sales_distribution.png",
        "seasonal_decomposition.png",
        "acf_pacf.png",
        "daily_sales_anomalies.png",
        "dataco_shipping_days.png",
        "dataco_late_delivery.png",
        *[f"price_demand_FOODS_3_{item:03d}.png" for item in range(1, 7)],
    ]
    return (
        PipelineStep(
            "M5 data preparation",
            "src.data_prep",
            (f"{processed}/m5_sample.parquet",),
        ),
        PipelineStep(
            "Exploratory data analysis",
            "src.eda",
            (
                f"{tables}/anomalies.csv",
                *(f"{figures}/{filename}" for filename in eda_figures),
            ),
        ),
        PipelineStep(
            "Feature engineering",
            "src.features",
            (f"{processed}/features.parquet",),
        ),
        PipelineStep(
            "Baseline forecasting",
            "src.baselines",
            (
                f"{tables}/baselines.csv",
                f"{processed}/baseline_forecasts.parquet",
            ),
        ),
        PipelineStep(
            "Forecast modeling",
            "src.forecaster",
            (
                f"{tables}/forecast_metrics.csv",
                f"{tables}/forecast_backtest.csv",
                f"{processed}/forecasts.parquet",
                f"{figures}/feature_importance.png",
                f"{figures}/shap_summary.png",
                f"{figures}/backtest_wape.png",
                *model_outputs,
            ),
        ),
        PipelineStep(
            "Lead-time analysis",
            "src.lead_time",
            (f"{tables}/lead_time_stats.csv",),
        ),
        PipelineStep(
            "Item segmentation",
            "src.segmentation",
            (
                f"{processed}/segments.parquet",
                f"{tables}/segment_profiles.csv",
                f"{figures}/segment_elbow.png",
                f"{figures}/segment_silhouette.png",
                f"{figures}/segment_clusters_pca.png",
                f"{figures}/abc_xyz_heatmap.png",
            ),
        ),
        PipelineStep(
            "Classical policy calculation",
            "src.classical_policy",
            (f"{tables}/classical_policy.csv",),
        ),
        PipelineStep(
            "Policy-evaluation simulation",
            "src.simulator",
            (
                f"{tables}/classical_policy.csv",
                f"{tables}/classical_simulation_summary.csv",
                f"{processed}/classical_simulation_daily.parquet",
            ),
        ),
        PipelineStep(
            "Stock-out risk model",
            "src.risk_model",
            (
                f"{tables}/risk_metrics.csv",
                f"{processed}/risk_predictions.parquet",
                f"{models}/stockout_classifier.joblib",
                f"{figures}/risk_precision_recall.png",
                f"{figures}/risk_confusion_matrix.png",
            ),
        ),
        PipelineStep(
            "Fuzzy risk membership functions",
            "src.fuzzy_risk",
            (f"{figures}/fuzzy_membership_functions.png",),
        ),
        PipelineStep(
            "Fuzzy evaluation and knowledge base",
            "src.knowledge_base",
            (
                f"{tables}/risk_metrics.csv",
                f"{tables}/kb_recommendations.csv",
                f"{models}/fuzzy_risk_engine.joblib",
                f"{figures}/risk_precision_recall.png",
                f"{figures}/risk_confusion_matrix.png",
            ),
        ),
        PipelineStep(
            "Genetic algorithm optimization",
            "src.ga_optimizer",
            (
                f"{tables}/ga_best_policy.csv",
                f"{tables}/ga_fitness_history.csv",
                f"{tables}/policy_comparison.csv",
                f"{tables}/policy_comparison_by_cluster.csv",
                f"{figures}/ga_convergence.png",
                f"{figures}/policy_cost_vs_fill.png",
            ),
        ),
        PipelineStep(
            "Final evaluation report",
            "src.evaluate",
            (
                f"{tables}/final_results.md",
                f"{tables}/limitations.md",
                f"{figures}/final_forecast_top_revenue.png",
                f"{figures}/final_policy_cost_breakdown.png",
                f"{figures}/final_fill_rate_vs_cost.png",
            ),
        ),
    )


def should_skip(
    step: PipelineStep,
    force: bool = False,
    project_root: Path = PROJECT_ROOT,
) -> bool:
    """Skip a step only when every declared output already exists."""
    return not force and all(
        (project_root / output).is_file()
        for output in step.outputs
    )


def run_pipeline(
    force: bool = False,
    steps: Sequence[PipelineStep] | None = None,
) -> None:
    """Run each module in dependency order, checking its saved outputs."""
    selected_steps = tuple(steps) if steps is not None else build_pipeline(load_config())
    for step in selected_steps:
        if should_skip(step, force):
            LOGGER.info("Skipping %s; declared outputs already exist", step.name)
            continue

        LOGGER.info("Running %s (%s)", step.name, step.module)
        subprocess.run(
            [sys.executable, "-m", step.module],
            cwd=PROJECT_ROOT,
            check=True,
        )
        missing = [
            output
            for output in step.outputs
            if not (PROJECT_ROOT / output).is_file()
        ]
        if missing:
            raise RuntimeError(
                f"{step.module} completed without producing: {', '.join(missing)}"
            )

    LOGGER.info("Pipeline complete")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rerun every pipeline step even when its outputs exist.",
    )
    args = parser.parse_args(argv)
    run_pipeline(force=args.force)


if __name__ == "__main__":
    main()
