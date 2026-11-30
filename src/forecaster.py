"""Train LightGBM demand forecasts and save test predictions."""

import logging
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMRegressor, early_stopping, log_evaluation

from src.config import PROJECT_ROOT, load_config
from src.metrics import rmse, wape


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

EXCLUDED_FEATURES = {
    "id", "item_id", "dept_id", "cat_id", "store_id", "state_id",
    "d", "d_num", "date", "wm_yr_wk", "weekday",
    "event_name_1", "event_name_2", "event_type_2",
    "snap_TX", "snap_WI", "sales",
    "price_pct_change_1w", "price_to_item_max_train", "store_mean_sales_train",
}


def get_model_features(frame: pd.DataFrame) -> list[str]:
    """Return the configured LightGBM feature list."""
    features = [
        column for column in frame.columns
        if column not in EXCLUDED_FEATURES
    ]
    if "event_type_1" in features:
        frame["event_type_1"] = frame["event_type_1"].astype("category")
    return features


def _make_common_model_params(seed: int) -> dict:
    """Return the common LightGBM parameter set."""
    return {
        "learning_rate": 0.05,
        "n_estimators": 2000,
        "num_leaves": 63,
        "min_child_samples": 50,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": seed,
        "verbosity": -1,
    }


def plot_feature_importance(
    model: LGBMRegressor,
    feature_names: list[str],
    output_path: Path,
) -> pd.DataFrame:
    """Save gain-based feature importance and return it as a table."""
    importances = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    top = importances.head(20)
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"][::-1], top["importance"][::-1])
    ax.set(title="LightGBM feature importance", xlabel="Importance", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return importances


def plot_shap_summary(
    model: LGBMRegressor,
    test_frame: pd.DataFrame,
    feature_names: list[str],
    seed: int,
    output_path: Path,
) -> None:
    """Save a SHAP summary plot for 5,000 random test rows."""
    sample_size = min(5000, len(test_frame))
    sample = test_frame[feature_names].sample(
        n=sample_size,
        random_state=seed,
    )
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    fig = plt.figure(figsize=(9, 7))
    shap.summary_plot(shap_values, sample, show=False)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_forecaster(config: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train all forecasts and save metrics, predictions, plots, and models."""
    project_config = config or load_config()
    seed = int(project_config["seed"])
    train_end = int(project_config["split"]["train_end"])
    valid_end = int(project_config["split"]["valid_end"])
    test_end = int(project_config["split"]["test_end"])

    input_path = PROJECT_ROOT / project_config["paths"]["processed"] / "features.parquet"
    frame = pd.read_parquet(input_path)
    feature_names = get_model_features(frame)
    LOGGER.info("Final model feature list (%d): %s", len(feature_names), feature_names)

    train = frame.loc[frame["d_num"] <= train_end].copy()
    valid = frame.loc[
        frame["d_num"].gt(train_end) & frame["d_num"].le(valid_end)
    ].copy()
    test = frame.loc[
        frame["d_num"].gt(valid_end) & frame["d_num"].le(test_end)
    ].copy()
    if test.empty:
        raise ValueError("The configured test window contains no feature rows")

    X_train = train[feature_names]
    y_train = train["sales"].astype("float32")
    X_valid = valid[feature_names]
    y_valid = valid["sales"].astype("float32")
    X_test = test[feature_names]

    main_params = _make_common_model_params(seed)
    main_params.update({
        "objective": "tweedie",
        "tweedie_variance_power": 1.1,
    })
    main_model = LGBMRegressor(**main_params)
    main_model.fit(
        X_train,
        y_train,
        eval_set=[(X_valid, y_valid)],
        eval_metric="rmse",
        categorical_feature=["event_type_1"],
        callbacks=[
            early_stopping(stopping_rounds=100, verbose=False),
            log_evaluation(period=100),
        ],
    )
    test_pred = np.clip(main_model.predict(X_test), 0.0, None)
    LOGGER.info("LightGBM best iteration: %d", int(main_model.best_iteration_))

    quantile_predictions: dict[float, np.ndarray] = {}
    quantile_params = _make_common_model_params(seed)
    quantile_params.update({
        "n_estimators": 500,
        "objective": "quantile",
    })
    quantile_models: dict[float, LGBMRegressor] = {}
    for quantile in (0.1, 0.5, 0.9):
        quantile_model = LGBMRegressor(alpha=quantile, **quantile_params)
        quantile_model.fit(
            X_train,
            y_train,
            eval_set=[(X_valid, y_valid)],
            eval_metric="quantile",
            categorical_feature=["event_type_1"],
            callbacks=[
                early_stopping(stopping_rounds=100, verbose=False),
                log_evaluation(period=100),
            ],
        )
        quantile_predictions[quantile] = np.clip(
            quantile_model.predict(X_test),
            0.0,
            None,
        )
        quantile_models[quantile] = quantile_model

    quantiles = np.column_stack([
        quantile_predictions[0.1],
        quantile_predictions[0.5],
        quantile_predictions[0.9],
    ])
    quantiles.sort(axis=1)
    q10, q50, q90 = quantiles[:, 0], quantiles[:, 1], quantiles[:, 2]

    predictions = pd.DataFrame({
        "id": test["id"].astype("category"),
        "d_num": test["d_num"].astype("int16"),
        "date": test["date"],
        "y_true": test["sales"].astype("float32"),
        "y_pred": test_pred.astype("float32"),
        "q10": q10.astype("float32"),
        "q50": q50.astype("float32"),
        "q90": q90.astype("float32"),
    }).reset_index(drop=True)

    coverage = float(
        ((predictions["y_true"] >= predictions["q10"])
         & (predictions["y_true"] <= predictions["q90"])).mean()
    )
    forecast_metrics = pd.DataFrame([{
        "model": "LightGBM",
        "wape": wape(predictions["y_true"], predictions["y_pred"]),
        "rmse": rmse(predictions["y_true"], predictions["y_pred"]),
        "coverage": coverage,
    }])

    baseline_path = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables" / "baselines.csv"
    baselines = pd.read_csv(baseline_path)
    baselines["coverage"] = np.nan
    metrics = pd.concat([forecast_metrics, baselines], ignore_index=True)

    figures_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "figures"
    models_dir = PROJECT_ROOT / "outputs" / "models"
    processed_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    tables_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    for directory in (figures_dir, models_dir, processed_dir, tables_dir):
        directory.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "lgbm_tweedie.joblib"
    joblib.dump(main_model, model_path)
    for quantile, quantile_model in quantile_models.items():
        quantile_name = str(quantile).replace(".", "")
        joblib.dump(
            quantile_model,
            models_dir / f"lgbm_quantile_{quantile_name}.joblib",
        )

    metrics_path = tables_dir / "forecast_metrics.csv"
    predictions_path = processed_dir / "forecasts.parquet"
    metrics.to_csv(metrics_path, index=False)
    predictions.to_parquet(predictions_path, index=False)

    importances = plot_feature_importance(
        main_model,
        feature_names,
        figures_dir / "feature_importance.png",
    )
    plot_shap_summary(
        main_model,
        test,
        feature_names,
        seed,
        figures_dir / "shap_summary.png",
    )

    LOGGER.info("Saved forecast metrics to %s", metrics_path)
    LOGGER.info("Saved test predictions to %s", predictions_path)
    LOGGER.info("Saved models to %s", models_dir)
    LOGGER.info("q10-q90 coverage: %.2f%%", coverage * 100.0)
    LOGGER.info("Top 10 features:\n%s", importances.head(10).to_string(index=False))
    return metrics, predictions


def main() -> None:
    """Run forecaster as a standalone module."""
    run_forecaster()


if __name__ == "__main__":
    main()
