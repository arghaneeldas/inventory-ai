"""Train a time-split stock-out risk classifier from simulated inventory history."""

import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, early_stopping
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

from src.classical_policy import calculate_classical_policy
from src.config import PROJECT_ROOT, load_config
from src.lead_time import load_shipping_data
from src.simulator import simulate


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

RISK_FEATURES = [
    "on_hand",
    "inventory_position",
    "days_of_cover",
    "pending_quantity",
    "rolling_demand_mean_7",
    "rolling_demand_std_7",
    "rolling_demand_mean_28",
    "rolling_demand_std_28",
    "expected_demand_lead_time",
    "ROP",
    "Q",
    "inventory_position_minus_ROP",
    "lead_time_mean",
    "lead_time_std",
    "supplier_delay_risk",
    "price",
    "snap_days_next_7",
    "event_days_next_7",
]


def add_stockout_labels(daily_log: pd.DataFrame, window: tuple[int, int]) -> pd.DataFrame:
    """Label any lost sale on t+1..t+7, leaving the trailing seven days unknown."""
    start_day, end_day = map(int, window)
    frame = daily_log.sort_values(["id", "d_num"], kind="stable").copy()
    grouped = frame.groupby("id", observed=True)["lost_sales"]
    future_loss = pd.Series(0, index=frame.index, dtype="int8")
    complete_label = pd.Series(True, index=frame.index)
    for offset in range(1, 8):
        shifted = grouped.shift(-offset)
        complete_label &= shifted.notna()
        future_loss |= shifted.fillna(0).gt(0).astype("int8")

    frame["stockout_next_7"] = future_loss
    valid = (
        frame["d_num"].between(start_day, end_day)
        & complete_label
    )
    return frame.loc[valid].copy()


def _calendar_lookahead(
    calendar_path,
    day_numbers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Count known SNAP and event days over t+1 through t+7."""
    calendar = pd.read_csv(calendar_path)
    calendar["d_num"] = calendar["d"].str.removeprefix("d_").astype("int32")
    max_day = int(max(calendar["d_num"].max(), day_numbers.max() + 7))
    snap = np.zeros(max_day + 1, dtype=np.int16)
    event = np.zeros(max_day + 1, dtype=np.int16)
    snap[calendar["d_num"].to_numpy()] = pd.to_numeric(
        calendar["snap_CA"], errors="coerce"
    ).fillna(0).to_numpy(dtype=np.int16)
    event_flag = (
        calendar["event_name_1"].notna()
        | calendar["event_type_1"].notna()
    ).astype(np.int16)
    event[calendar["d_num"].to_numpy()] = event_flag.to_numpy()
    snap_prefix = np.concatenate(([0], np.cumsum(snap, dtype=np.int32)))
    event_prefix = np.concatenate(([0], np.cumsum(event, dtype=np.int32)))
    starts = day_numbers.astype(np.int64)
    ends = np.minimum(starts + 7, max_day)
    return (
        (snap_prefix[ends + 1] - snap_prefix[starts + 1]).astype("int8"),
        (event_prefix[ends + 1] - event_prefix[starts + 1]).astype("int8"),
    )


def _rolling_demand_features(
    daily_rows: pd.DataFrame,
    demand_df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate rolling demand statistics including current day t."""
    item_ids = pd.Index(daily_rows["id"].astype(str).unique())
    item_positions = {item_id: index for index, item_id in enumerate(item_ids)}
    min_day = int(daily_rows["d_num"].min()) - 28
    max_day = int(daily_rows["d_num"].max())
    day_count = max_day - min_day + 1
    demand_values = np.zeros((len(item_ids), day_count), dtype=np.float32)

    source = demand_df.loc[
        demand_df["d_num"].between(min_day, max_day),
        ["id", "d_num", "sales"],
    ].copy()
    source["id"] = source["id"].astype(str)
    source["item_position"] = source["id"].map(item_positions)
    source = source.dropna(subset=["item_position"])
    item_index = source["item_position"].to_numpy(dtype=np.int32)
    day_index = source["d_num"].to_numpy(dtype=np.int32) - min_day
    demand_values[item_index, day_index] = source["sales"].to_numpy(dtype=np.float32)

    cumulative = np.concatenate(
        [
            np.zeros((len(item_ids), 1), dtype=np.float64),
            np.cumsum(demand_values, axis=1, dtype=np.float64),
        ],
        axis=1,
    )
    cumulative_square = np.concatenate(
        [
            np.zeros((len(item_ids), 1), dtype=np.float64),
            np.cumsum(np.square(demand_values, dtype=np.float64), axis=1),
        ],
        axis=1,
    )
    item_indices = daily_rows["id"].astype(str).map(item_positions).to_numpy(dtype=np.int32)
    target_days = daily_rows["d_num"].to_numpy(dtype=np.int32) - min_day

    for window in (7, 28):
        starts = np.maximum(0, target_days - window + 1)
        ends = target_days + 1
        counts = ends - starts
        sums = cumulative[item_indices, ends] - cumulative[item_indices, starts]
        square_sums = (
            cumulative_square[item_indices, ends]
            - cumulative_square[item_indices, starts]
        )
        means = sums / counts
        variances = np.maximum(square_sums / counts - np.square(means), 0.0)
        daily_rows[f"rolling_demand_mean_{window}"] = means.astype("float32")
        daily_rows[f"rolling_demand_std_{window}"] = np.sqrt(variances).astype("float32")
    return daily_rows


def build_risk_features(
    daily_log: pd.DataFrame,
    demand_df: pd.DataFrame,
    policy_df: pd.DataFrame,
    shipping_data: pd.DataFrame,
    calendar_path,
) -> pd.DataFrame:
    """Join simulator state, trailing demand, policy, supplier, and calendar features."""
    frame = daily_log.copy()
    frame["id"] = frame["id"].astype(str)
    frame = _rolling_demand_features(frame, demand_df)
    policy = policy_df.copy()
    policy["id"] = policy["id"].astype(str)
    frame = frame.merge(
        policy[["id", "ROP", "Q", "SS"]],
        on="id",
        how="left",
        validate="many_to_one",
    )

    supplier_stats = (
        shipping_data.groupby("Shipping Mode", observed=True)
        .agg(
            lead_time_mean=("Days for shipping (real)", "mean"),
            lead_time_std=("Days for shipping (real)", "std"),
            supplier_delay_risk=("Late_delivery_risk", "mean"),
        )
    )
    frame["lead_time_mean"] = frame["shipping_mode"].map(
        supplier_stats["lead_time_mean"]
    )
    frame["lead_time_std"] = frame["shipping_mode"].map(
        supplier_stats["lead_time_std"]
    )
    frame["supplier_delay_risk"] = frame["shipping_mode"].map(
        supplier_stats["supplier_delay_risk"]
    )
    frame["expected_demand_lead_time"] = (
        frame["rolling_demand_mean_28"] * frame["lead_time_mean"]
    )
    frame["inventory_position_minus_ROP"] = (
        frame["inventory_position"] - frame["ROP"]
    )

    snap_count, event_count = _calendar_lookahead(
        calendar_path,
        frame["d_num"].to_numpy(dtype=np.int32),
    )
    frame["snap_days_next_7"] = snap_count
    frame["event_days_next_7"] = event_count
    frame[RISK_FEATURES] = frame[RISK_FEATURES].replace(
        [np.inf, -np.inf],
        np.nan,
    )
    return frame


def _best_f1_threshold(labels: pd.Series, probabilities: np.ndarray) -> float:
    """Choose the validation threshold that maximizes F1."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    if thresholds.size == 0:
        return 0.5
    denominator = precision[:-1] + recall[:-1]
    f1_values = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return float(thresholds[int(np.argmax(f1_values))])


def _metric_row(
    name: str,
    labels: np.ndarray,
    alerts: np.ndarray,
    scores: np.ndarray,
    threshold: float | None,
) -> dict:
    """Calculate classification metrics for one alerting method."""
    return {
        "model": name,
        "positive_rate": float(np.mean(labels)),
        "alert_rate": float(np.mean(alerts)),
        "precision": float(precision_score(labels, alerts, zero_division=0)),
        "recall": float(recall_score(labels, alerts, zero_division=0)),
        "f1": float(f1_score(labels, alerts, zero_division=0)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "threshold": threshold,
    }


def _save_evaluation_figures(
    labels: np.ndarray,
    probabilities: np.ndarray,
    classifier_alerts: np.ndarray,
    rule_alerts: np.ndarray,
    figures_dir,
) -> None:
    """Save PR curves and confusion matrices for classifier and rule baseline."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, scores in (
        ("LightGBM", probabilities),
        ("Rule baseline", rule_alerts.astype(float)),
    ):
        precision, recall, _ = precision_recall_curve(labels, scores)
        ax.plot(recall, precision, label=name)
    ax.set(
        title="Stock-out risk precision-recall curve",
        xlabel="Recall",
        ylabel="Precision",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "risk_precision_recall.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name, alerts in (
        (axes[0], "LightGBM", classifier_alerts),
        (axes[1], "Rule baseline", rule_alerts),
    ):
        matrix = confusion_matrix(labels, alerts, labels=[0, 1])
        image = ax.imshow(matrix, cmap="Blues")
        ax.set(
            title=name,
            xlabel="Predicted",
            ylabel="Actual",
            xticks=[0, 1],
            yticks=[0, 1],
        )
        for (row, column), value in np.ndenumerate(matrix):
            ax.text(column, row, str(value), ha="center", va="center")
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8)
    fig.suptitle("Stock-out risk confusion matrices")
    fig.savefig(figures_dir / "risk_confusion_matrix.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_risk_model(config: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build simulations and train/evaluate the stock-out classifier."""
    project_config = config or load_config()
    seed = int(project_config["seed"])
    processed_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    tables_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    models_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "models"
    figures_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "figures"
    for directory in (processed_dir, tables_dir, models_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    demand = pd.read_parquet(processed_dir / "m5_sample.parquet")
    shipping_data = load_shipping_data(project_config)
    train_window = (1100, 1703)
    test_window = tuple(int(day) for day in project_config["split"]["policy_eval"])

    train_policy = calculate_classical_policy(
        demand,
        project_config,
        as_of_day=1099,
    )
    train_daily, _ = simulate(
        train_policy,
        demand,
        train_window,
        np.random.default_rng(seed),
        config=project_config,
    )
    test_policy = calculate_classical_policy(
        demand,
        project_config,
        as_of_day=test_window[0] - 1,
    )
    test_daily, _ = simulate(
        test_policy,
        demand,
        test_window,
        np.random.default_rng(seed),
        config=project_config,
    )
    test_daily.to_parquet(
        processed_dir / "classical_simulation_daily.parquet",
        index=False,
    )

    calendar_path = (
        PROJECT_ROOT
        / project_config["paths"]["raw_m5"]
        / "calendar.csv"
    )
    train_features = build_risk_features(
        train_daily,
        demand,
        train_policy,
        shipping_data,
        calendar_path,
    )
    test_features = build_risk_features(
        test_daily,
        demand,
        test_policy,
        shipping_data,
        calendar_path,
    )
    train_labelled = add_stockout_labels(train_features, train_window)
    test_labelled = add_stockout_labels(test_features, test_window)

    training = train_labelled.loc[
        train_labelled["d_num"].between(1100, 1520)
    ].copy()
    validation = train_labelled.loc[
        train_labelled["d_num"].between(1521, 1696)
    ].copy()
    testing = test_labelled.copy()
    if training.empty or validation.empty or testing.empty:
        raise ValueError("Train, validation, and test splits must all contain labelled rows")

    LOGGER.info(
        "Risk rows: train=%d, validation=%d, test=%d",
        len(training),
        len(validation),
        len(testing),
    )
    LOGGER.info(
        "Positive rates: train=%.4f, validation=%.4f, test=%.4f",
        training["stockout_next_7"].mean(),
        validation["stockout_next_7"].mean(),
        testing["stockout_next_7"].mean(),
    )

    model = LGBMClassifier(
        is_unbalance=True,
        random_state=seed,
        n_estimators=1000,
        learning_rate=0.05,
        num_leaves=31,
        verbosity=-1,
    )
    model.fit(
        training[RISK_FEATURES],
        training["stockout_next_7"],
        eval_set=[(
            validation[RISK_FEATURES],
            validation["stockout_next_7"],
        )],
        eval_metric="binary_logloss",
        callbacks=[early_stopping(stopping_rounds=75, verbose=False)],
    )

    validation_probability = model.predict_proba(validation[RISK_FEATURES])[:, 1]
    threshold = _best_f1_threshold(
        validation["stockout_next_7"],
        validation_probability,
    )
    test_probability = model.predict_proba(testing[RISK_FEATURES])[:, 1]
    classifier_alert = test_probability >= threshold
    labels = testing["stockout_next_7"].to_numpy(dtype=np.int8)

    baseline_alert = (
        testing["inventory_position"].to_numpy()
        < (
            testing["rolling_demand_mean_7"].to_numpy() * 7.0
            + testing["SS"].to_numpy()
        )
    )
    metrics = pd.DataFrame([
        _metric_row(
            "Rule baseline",
            labels,
            baseline_alert,
            baseline_alert.astype(float),
            None,
        ),
        _metric_row(
            "LightGBM",
            labels,
            classifier_alert,
            test_probability,
            threshold,
        ),
    ])
    predictions = testing[["id", "d_num"]].copy()
    predictions["risk_prob"] = test_probability.astype("float32")
    predictions["alert"] = classifier_alert.astype("int8")
    predictions["label"] = labels
    predictions = predictions[["id", "d_num", "risk_prob", "alert", "label"]]

    model_path = models_dir / "stockout_classifier.joblib"
    metrics_path = tables_dir / "risk_metrics.csv"
    prediction_path = processed_dir / "risk_predictions.parquet"
    joblib.dump(model, model_path)
    metrics.to_csv(metrics_path, index=False)
    predictions.to_parquet(prediction_path, index=False)
    _save_evaluation_figures(
        labels,
        test_probability,
        classifier_alert,
        baseline_alert,
        figures_dir,
    )

    LOGGER.info("Validation-selected F1 threshold: %.6f", threshold)
    LOGGER.info("Best classifier iteration: %d", int(model.best_iteration_ or 0))
    LOGGER.info("Risk metrics:\n%s", metrics.to_string(index=False))
    LOGGER.info("Saved model: %s", model_path)
    LOGGER.info("Saved predictions: %s", prediction_path)
    return metrics, predictions


def main() -> None:
    """Run the time-split stock-out classifier."""
    run_risk_model()


if __name__ == "__main__":
    main()
