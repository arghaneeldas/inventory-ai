"""Rolling-origin, horizon-bucket LightGBM demand forecasting."""

import logging
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor, early_stopping

from src.config import PROJECT_ROOT, load_config
from src.metrics import rmse, wape


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

EXCLUDED_FEATURES = {
    "id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
    "d", "d_num", "date", "wm_yr_wk", "weekday",
    "event_name_1", "event_name_2", "event_type_2",
    "snap_TX", "snap_WI", "sales", "feature_shift",
}


def get_model_features(frame: pd.DataFrame, shift: int) -> list[str]:
    """Return all model features except identifiers, targets, and duplicates."""
    excluded = EXCLUDED_FEATURES | {
        "year",
        "week_of_year",
        "item_mean_sales_train",
        "store_mean_sales_train",
        "price_pct_change_1w",
        "price_to_item_max_train",
    }
    expected_lags = {
        f"lag_{shift}",
        f"lag_{shift + 7}",
        f"lag_{shift + 14}",
        f"lag_{shift + 28}",
    }
    return [
        column for column in frame.columns
        if column not in excluded
        and (not column.startswith("lag_") or column in expected_lags)
    ]


def _model_params(seed: int, objective: str, alpha: float | None = None) -> dict:
    """Create the requested Tweedie or quantile LightGBM parameters."""
    params = {
        "objective": objective,
        "learning_rate": 0.05,
        "n_estimators": 2000 if objective == "tweedie" else 500,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "verbosity": -1,
    }
    if objective == "tweedie":
        params["tweedie_variance_power"] = 1.1
    else:
        params["alpha"] = alpha
    return params


def _fit_with_early_stopping(
    training: pd.DataFrame,
    validation: pd.DataFrame,
    feature_names: list[str],
    seed: int,
    objective: str,
    alpha: float | None = None,
) -> tuple[LGBMRegressor, int]:
    """Select the tree count on the trailing 28-day validation window."""
    model = LGBMRegressor(**_model_params(seed, objective, alpha))
    model.fit(
        training[feature_names],
        training["sales"].astype("float32"),
        eval_set=[(
            validation[feature_names],
            validation["sales"].astype("float32"),
        )],
        categorical_feature=["event_type_1"],
        callbacks=[early_stopping(stopping_rounds=100, verbose=False)],
    )
    best_iteration = int(model.best_iteration_ or model.n_estimators)
    return model, best_iteration


def _refit_model(
    rows: pd.DataFrame,
    feature_names: list[str],
    seed: int,
    objective: str,
    best_iteration: int,
    alpha: float | None = None,
) -> LGBMRegressor:
    """Refit a selected model on all observations available at the origin."""
    params = _model_params(seed, objective, alpha)
    params["n_estimators"] = best_iteration
    model = LGBMRegressor(**params)
    model.fit(
        rows[feature_names],
        rows["sales"].astype("float32"),
        categorical_feature=["event_type_1"],
    )
    return model


def _baseline_predictions(
    observed: pd.DataFrame,
    future: pd.DataFrame,
    origin: int,
) -> dict[str, np.ndarray]:
    """Forecast each item's next 28 days using only demand through origin."""
    last_sales = (
        observed.loc[observed["d_num"] == origin]
        .set_index("id")["sales"]
    )
    last_week = {
        day: observed.loc[observed["d_num"] == day].set_index("id")["sales"]
        for day in range(origin - 6, origin + 1)
    }
    moving_average = (
        observed.loc[observed["d_num"].between(origin - 27, origin)]
        .groupby("id", observed=True)["sales"]
        .mean()
    )

    naive_values = (
        future["id"].map(last_sales).fillna(0.0).to_numpy(dtype="float32")
    )
    ma_values = (
        future["id"].map(moving_average).fillna(0.0).to_numpy(dtype="float32")
    )
    seasonal_values = np.empty(len(future), dtype="float32")
    future_days = future["d_num"].to_numpy()
    future_ids = future["id"].to_numpy()
    for row_index, (item_id, day) in enumerate(zip(future_ids, future_days)):
        day_of_last_week = origin - 6 + ((int(day) - origin - 1) % 7)
        seasonal_values[row_index] = last_week[day_of_last_week].get(item_id, 0.0)

    return {
        "Naive": naive_values,
        "Seasonal naive": seasonal_values,
        "MA28": ma_values,
    }


def _score_forecast(
    actual: np.ndarray,
    predicted: np.ndarray,
    ids: pd.Series,
    horizon_weeks: np.ndarray,
    quantiles: np.ndarray | None = None,
) -> dict[str, float]:
    """Calculate daily, weekly-aggregate, bias, and interval metrics."""
    weekly = pd.DataFrame({
        "id": ids.to_numpy(),
        "horizon_week": horizon_weeks,
        "actual": actual,
        "predicted": predicted,
    }).groupby(["id", "horizon_week"], observed=True)[
        ["actual", "predicted"]
    ].sum()
    result = {
        "daily_wape": wape(actual, predicted),
        "rmse": rmse(actual, predicted),
        "weekly_total_wape": wape(weekly["actual"], weekly["predicted"]),
        "bias": float(np.sum(predicted) / np.sum(actual)),
        "q10_q90_coverage": np.nan,
    }
    if quantiles is not None:
        result["q10_q90_coverage"] = float(
            ((actual >= quantiles[:, 0]) & (actual <= quantiles[:, 2])).mean()
        )
    return result


def _save_feature_plots(
    model: LGBMRegressor,
    feature_names: list[str],
    week_one_test: pd.DataFrame,
    figures_dir: Path,
    seed: int,
) -> None:
    """Save week-one importance and SHAP summary plots."""
    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).head(20)

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(importance["feature"][::-1], importance["importance"][::-1])
    ax.set(title="Week 1 model feature importance", xlabel="Importance", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(figures_dir / "feature_importance.png", dpi=150)
    plt.close(fig)

    sample = week_one_test[feature_names].sample(
        n=min(5000, len(week_one_test)),
        random_state=seed,
    )
    shap_values = shap.TreeExplainer(model).shap_values(sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap.summary_plot(shap_values, sample, show=False)
    plt.tight_layout()
    plt.savefig(figures_dir / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()


def _plot_backtest_wape(backtest: pd.DataFrame, output_path: Path) -> None:
    """Save grouped daily-WAPE bars for LightGBM and the requested baselines."""
    selected = backtest.loc[
        backtest["model"].isin(["LightGBM", "MA28", "Seasonal naive"])
    ]
    origins = sorted(selected["origin"].unique())
    models = ["LightGBM", "MA28", "Seasonal naive"]
    x = np.arange(len(origins))
    width = 0.24
    fig, ax = plt.subplots(figsize=(10, 5))
    for index, model_name in enumerate(models):
        values = (
            selected.loc[selected["model"] == model_name]
            .set_index("origin")["daily_wape"]
            .reindex(origins)
        )
        ax.bar(x + (index - 1) * width, values, width, label=model_name)
    ax.set_xticks(x, [str(origin) for origin in origins])
    ax.set_xlabel("Forecast origin (d_num)")
    ax.set_ylabel("Daily WAPE")
    ax.set_title("Rolling-origin daily WAPE")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_forecaster(config: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all rolling origins and save backtest and final-origin artifacts."""
    started = time.perf_counter()
    project_config = config or load_config()
    seed = int(project_config["seed"])
    train_start = int(project_config["forecast"]["train_start"])
    shifts = [int(value) for value in project_config["forecast"]["horizon_shifts"]]
    origins = [int(value) for value in project_config["forecast"]["backtest_origins"]]

    input_path = PROJECT_ROOT / project_config["paths"]["processed"] / "features.parquet"
    features_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    raw = pd.read_parquet(
        input_path,
        filters=[("feature_shift", "=", shifts[0])],
    )
    feature_names = get_model_features(raw, shifts[0])
    LOGGER.info("Final model feature list (%d): %s", len(feature_names), feature_names)
    del raw
    source_for_baseline = pd.read_parquet(
        PROJECT_ROOT / project_config["paths"]["processed"] / "m5_sample.parquet"
    )

    backtest_rows: list[dict] = []
    final_predictions: pd.DataFrame | None = None
    final_week_one_model: LGBMRegressor | None = None
    final_week_one_test: pd.DataFrame | None = None
    final_feature_names: list[str] | None = None
    models_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    for origin in origins:
        LOGGER.info("Starting rolling-origin backtest at d_%d", origin)
        origin_parts: list[pd.DataFrame] = []
        observed = source_for_baseline.loc[
            source_for_baseline["d_num"].between(train_start, origin)
        ]
        future_actuals = source_for_baseline.loc[
            source_for_baseline["d_num"].between(origin + 1, origin + 28)
        ].copy()
        if future_actuals.empty:
            raise ValueError(f"No actual rows found after forecast origin d_{origin}")
        future_actuals["horizon_week"] = (
            (future_actuals["d_num"] - origin - 1) // 7 + 1
        ).astype("int8")

        baseline_preds = _baseline_predictions(observed, future_actuals, origin)
        actual = future_actuals["sales"].to_numpy(dtype="float32")
        for model_name, predicted in baseline_preds.items():
            score = _score_forecast(
                actual,
                predicted,
                future_actuals["id"],
                future_actuals["horizon_week"].to_numpy(),
            )
            backtest_rows.append({"origin": origin, "model": model_name, **score})

        for shift in shifts:
            origin_features = pd.read_parquet(
                input_path,
                filters=[("feature_shift", "=", shift)],
            )
            if origin_features.empty:
                raise ValueError(f"No feature rows found for horizon shift {shift}")

            model_features = get_model_features(origin_features, shift)
            LOGGER.info(
                "Shift %d model features (%d): %s",
                shift,
                len(model_features),
                model_features,
            )
            if origin_features["event_type_1"].dtype.name != "category":
                origin_features["event_type_1"] = origin_features["event_type_1"].astype("category")

            bucket_start = origin + shift - 6
            bucket_end = origin + shift
            train_rows = origin_features.loc[
                origin_features["d_num"].between(train_start, origin)
            ]
            early_train = train_rows.loc[train_rows["d_num"] < origin - 27]
            validation = train_rows.loc[
                train_rows["d_num"].between(origin - 27, origin)
            ]
            if early_train.empty or validation.empty:
                raise ValueError(f"Insufficient training/validation rows at d_{origin}, shift {shift}")

            first_stage_models: dict[tuple[str, float | None], tuple[LGBMRegressor, int]] = {}
            for objective, alpha in (
                ("tweedie", None),
                ("quantile", 0.1),
                ("quantile", 0.5),
                ("quantile", 0.9),
            ):
                first_stage_models[(objective, alpha)] = _fit_with_early_stopping(
                    early_train,
                    validation,
                    model_features,
                    seed,
                    objective,
                    alpha,
                )

            refit_models: dict[tuple[str, float | None], LGBMRegressor] = {}
            for key, (_, best_iteration) in first_stage_models.items():
                objective, alpha = key
                refit_models[key] = _refit_model(
                    train_rows,
                    model_features,
                    seed,
                    objective,
                    best_iteration,
                    alpha,
                )

            bucket_test = origin_features.loc[
                origin_features["d_num"].between(bucket_start, bucket_end)
            ].copy()
            expected_days = list(range(bucket_start, bucket_end + 1))
            if bucket_test["d_num"].nunique() != len(expected_days):
                raise ValueError(
                    f"Incomplete week {shift // 7} rows at d_{origin}, shift {shift}"
                )

            X_bucket = bucket_test[model_features]
            main_model = refit_models[("tweedie", None)]
            prediction = np.clip(main_model.predict(X_bucket), 0.0, None)
            quantile_values = np.column_stack([
                np.clip(refit_models[("quantile", quantile)].predict(X_bucket), 0.0, None)
                for quantile in (0.1, 0.5, 0.9)
            ])
            quantile_values.sort(axis=1)

            bucket_actual = bucket_test["sales"].to_numpy(dtype="float32")
            bucket_week = np.full(len(bucket_test), shift // 7, dtype="int8")
            origin_parts.append(pd.DataFrame({
                "id": bucket_test["id"].astype("category"),
                "d_num": bucket_test["d_num"].astype("int16"),
                "date": bucket_test["date"],
                "horizon_week": bucket_week,
                "y_true": bucket_actual,
                "y_pred": prediction.astype("float32"),
                "q10": quantile_values[:, 0].astype("float32"),
                "q50": quantile_values[:, 1].astype("float32"),
                "q90": quantile_values[:, 2].astype("float32"),
            }))

            if origin == origins[-1]:
                week_number = shift // 7
                for objective, alpha in refit_models:
                    model = refit_models[(objective, alpha)]
                    if objective == "tweedie":
                        model_filename = (
                            f"lgbm_tweedie_origin_{origin}_week_{week_number}.joblib"
                        )
                    else:
                        quantile_label = str(alpha).replace(".", "")
                        model_filename = (
                            f"lgbm_quantile_{quantile_label}_origin_{origin}_week_{week_number}.joblib"
                        )
                    joblib.dump(model, models_dir / model_filename)

                if shift == shifts[0]:
                    final_week_one_model = main_model
                    final_week_one_test = bucket_test
                    final_feature_names = model_features

            LOGGER.info(
                "Completed origin d_%d week %d (shift %d); Tweedie trees=%d",
                origin,
                shift // 7,
                shift,
                first_stage_models[("tweedie", None)][1],
            )

        if origin_parts:
            combined = pd.concat(origin_parts, ignore_index=True)
            combined_score = _score_forecast(
                combined["y_true"].to_numpy(),
                combined["y_pred"].to_numpy(),
                combined["id"],
                combined["horizon_week"].to_numpy(),
                combined[["q10", "q50", "q90"]].to_numpy(),
            )
            backtest_rows.append({
                "origin": origin,
                "model": "LightGBM",
                **combined_score,
            })
            if origin == origins[-1]:
                final_predictions = combined.sort_values(
                    ["id", "d_num"], kind="stable"
                ).reset_index(drop=True)

    backtest = pd.DataFrame(backtest_rows)
    backtest_path = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables" / "forecast_backtest.csv"
    metrics_path = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables" / "forecast_metrics.csv"
    figures_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "figures"
    tables_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    processed_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    for directory in (tables_dir, figures_dir, processed_dir):
        directory.mkdir(parents=True, exist_ok=True)
    backtest.to_csv(backtest_path, index=False)

    mean_metrics = (
        backtest.groupby("model", observed=True)[
            ["daily_wape", "rmse", "weekly_total_wape", "bias", "q10_q90_coverage"]
        ]
        .mean()
        .reset_index()
    )
    mean_metrics.to_csv(metrics_path, index=False)

    if final_predictions is None:
        raise RuntimeError("The configured final origin did not produce predictions")
    final_predictions.to_parquet(processed_dir / "forecasts.parquet", index=False)
    _plot_backtest_wape(backtest, figures_dir / "backtest_wape.png")

    if (
        final_week_one_model is None
        or final_week_one_test is None
        or final_feature_names is None
    ):
        raise RuntimeError("Week-one final-origin model was not retained")
    _save_feature_plots(
        final_week_one_model,
        final_feature_names,
        final_week_one_test,
        figures_dir,
        seed,
    )

    elapsed = time.perf_counter() - started
    LOGGER.info("Saved rolling-origin backtest to %s", backtest_path)
    LOGGER.info("Saved mean model metrics to %s", metrics_path)
    LOGGER.info("Saved final-origin predictions to %s", processed_dir / "forecasts.parquet")
    LOGGER.info("Backtest runtime: %.2f seconds (%.2f minutes)", elapsed, elapsed / 60)
    return backtest, mean_metrics


def main() -> None:
    """Run the rolling-origin forecaster."""
    run_forecaster()


if __name__ == "__main__":
    main()
