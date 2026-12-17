"""Pure-Python forward chaining for inventory policy recommendations.

Rule 1: Stock(p) < ROP(p) AND NOT PendingOrder(p) -> Reorder(p)
Rule 2: Class(p, A) -> ServiceLevel(p, 0.98)
        Class(p, B) -> ServiceLevel(p, 0.95)
        Class(p, C) -> ServiceLevel(p, 0.90)
Rule 3: Class(p, Z) -> UseIntermittentMethod(p)
Rule 4: SupplierRisk(p) > 0.5 -> IncreaseSafetyStock(p, 20%)
Rule 5: RiskLevel(p, CRITICAL) AND Class(p, A) -> ExpediteOrder(p)
Rule 6: RiskLevel(p, CRITICAL) OR RiskLevel(p, HIGH) -> Alert(p)
Rule 7: Stock(p) > 3 * EOQ(p) AND Class(p, C) -> FlagOverstock(p)
"""

from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Any, Callable, Iterable, Mapping

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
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
from src.linear_risk import train, score, levels

from src.lead_time import load_shipping_data
from src.risk_model import (
    add_stockout_labels,
    build_risk_features,
)
from src.simulator import simulate

LOGGER = logging.getLogger(__name__)

@dataclass(frozen=True)
class Fact:
    """A single attribute/value fact for one item."""

    attribute: str
    value: Any

@dataclass(frozen=True)
class Rule:
    """A named inference rule with its condition, conclusion, and FOL text."""

    name: str
    condition: Callable[[Mapping[str, Any]], bool]
    conclusion: Callable[[dict[str, Any]], bool]
    text: str
    fol: str

def _set_fact(facts: dict[str, Any], key: str, value: Any) -> bool:
    """Add a fact only when it contributes new information."""
    if facts.get(key) == value:
        return False
    facts[key] = value
    return True

def _add_action(facts: dict[str, Any], action: str) -> bool:
    actions = facts.setdefault("actions", [])
    if action in actions:
        return False
    actions.append(action)
    return True

def _pending_order(facts: Mapping[str, Any]) -> bool:
    return bool(facts.get("pending_order", False)) or float(
        facts.get("pending_quantity", 0) or 0
    ) > 0

def _conclude_action(
    facts: dict[str, Any],
    key: str,
    value: Any,
    action: str,
) -> bool:
    changed = _set_fact(facts, key, value)
    action_added = _add_action(facts, action)
    return changed or action_added

def _service_level_conclusion(facts: dict[str, Any]) -> bool:
    service_level = {"A": 0.98, "B": 0.95, "C": 0.90}[str(facts["abc"]).upper()]
    changed = _set_fact(facts, "service_level", service_level)
    return _add_action(facts, f"ServiceLevel={service_level:.2f}") or changed

def _rule(
    number: int,
    title: str,
    condition: Callable[[Mapping[str, Any]], bool],
    conclusion: Callable[[dict[str, Any]], bool],
    text: str,
    fol: str,
) -> Rule:
    return Rule(f"Rule {number}: {title}", condition, conclusion, text, fol)

RULES: tuple[Rule, ...] = (
    _rule(
        1,
        "Reorder below ROP without pending order",
        lambda f: (
            f.get("stock", f.get("on_hand", float("inf")))
            < f.get("ROP", float("-inf"))
            and not _pending_order(f)
        ),
        lambda f: _conclude_action(f, "reorder", True, "Reorder"),
        "Stock is below ROP and there is no pending order; reorder the item.",
        "Stock(p) < ROP(p) AND NOT PendingOrder(p) -> Reorder(p)",
    ),
    _rule(
        2,
        "Set ABC service level",
        lambda f: str(f.get("abc", "")).upper() in {"A", "B", "C"}
        and "service_level" not in f,
        _service_level_conclusion,
        "Assign the service level associated with the item's ABC class.",
        "Class(p,A)->ServiceLevel(p,0.98); "
        "Class(p,B)->ServiceLevel(p,0.95); Class(p,C)->ServiceLevel(p,0.90)",
    ),
    _rule(
        3,
        "Use intermittent-demand method for Z items",
        lambda f: str(f.get("xyz", "")).upper() == "Z"
        and not f.get("use_intermittent_method", False),
        lambda f: _conclude_action(
            f,
            "use_intermittent_method",
            True,
            "UseIntermittentMethod",
        ),
        "Z-class demand is intermittent; use an intermittent-demand method.",
        "Class(p,Z) -> UseIntermittentMethod(p)",
    ),
    _rule(
        4,
        "Increase safety stock for risky supplier",
        lambda f: f.get("supplier_risk", 0) > 0.5
        and "safety_stock_increase_pct" not in f,
        lambda f: _conclude_action(
            f,
            "safety_stock_increase_pct",
            20,
            "IncreaseSafetyStock=20%",
        ),
        "Supplier delay risk exceeds 0.5; increase safety stock by 20%.",
        "SupplierRisk(p) > 0.5 -> IncreaseSafetyStock(p,20%)",
    ),
    _rule(
        5,
        "Expedite critical A-class item",
        lambda f: (
            str(f.get("linear_risk_label", "")).upper() == "CRITICAL"
            and str(f.get("risk_level", "")).upper() == "CRITICAL"
            and str(f.get("abc", "")).upper() == "A"
            and not f.get("expedite", False)
        ),
        lambda f: _conclude_action(f, "expedite", True, "Expedite"),
        "Linear risk is CRITICAL and the item is class A; expedite its order.",
        "RiskLevel(p,CRITICAL) AND Class(p,A) -> ExpediteOrder(p)",
    ),
    _rule(
        6,
        "Alert on high or critical risk",
        lambda f: str(f.get("risk_level", "")).upper() in {"HIGH", "CRITICAL"}
        and not f.get("alert", False),
        lambda f: _conclude_action(f, "alert", True, "Alert"),
        "Risk level is HIGH or CRITICAL; raise an alert.",
        "RiskLevel(p,CRITICAL) OR RiskLevel(p,HIGH) -> Alert(p)",
    ),
    _rule(
        7,
        "Flag overstocked C-class item",
        lambda f: (
            str(f.get("abc", "")).upper() == "C"
            and f.get("stock", f.get("on_hand", 0))
            > 3 * f.get("EOQ", float("inf"))
            and not f.get("overstock", False)
        ),
        lambda f: _conclude_action(f, "overstock", True, "Overstock"),
        "Class C stock exceeds three times EOQ; flag overstock.",
        "Stock(p) > 3*EOQ(p) AND Class(p,C) -> FlagOverstock(p)",
    ),
)

LINEAR_BRIDGE = Rule(
    name="Linear bridge: copy engine label to risk level",
    condition=lambda f: (
        str(f.get("linear_risk_label", "")).upper()
        in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        and str(f.get("risk_level", "")).upper()
        != str(f.get("linear_risk_label", "")).upper()
    ),
    conclusion=lambda f: _set_fact(
        f,
        "risk_level",
        str(f["linear_risk_label"]).upper(),
    ),
    text="Make the linear engine's label available to downstream risk rules.",
    fol="LinearRiskLabel(p,r) -> RiskLevel(p,r)",
)

def infer(
    facts: Mapping[str, Any] | Iterable[Fact],
) -> tuple[dict[str, Any], list[str]]:
    """Apply rules until no new facts are produced; return facts and fired-rule trace."""
    if isinstance(facts, Mapping):
        inferred = dict(facts)
    else:
        inferred = {}
        for fact in facts:
            if fact.attribute in inferred and inferred[fact.attribute] != fact.value:
                raise ValueError(f"Conflicting facts for {fact.attribute!r}")
            inferred[fact.attribute] = fact.value
    if "actions" in inferred:
        inferred["actions"] = list(inferred["actions"])

    trace: list[str] = []
    fired: set[str] = set()
    rules = (LINEAR_BRIDGE, *RULES)
    while True:
        changed = False
        for rule in rules:
            if rule.name in fired or not rule.condition(inferred):
                continue
            if rule.conclusion(inferred):
                fired.add(rule.name)
                trace.append(rule.name)
                changed = True
        if not changed:
            return inferred, trace

def facts_from_mapping(values: Mapping[str, Any]) -> list[Fact]:
    """Convert an item attribute mapping into explicit facts."""
    return [Fact(key, value) for key, value in values.items()]

def _save_risk_figures(
    labels: np.ndarray,
    linear_scores: np.ndarray,
    linear_alerts: np.ndarray,

    classifier_scores: np.ndarray,
    classifier_alerts: np.ndarray,
    rule_alerts: np.ndarray,
    figures_dir: Path,
) -> None:
    """Save combined precision-recall and alert confusion-matrix figures."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, scores in (
        ("Linear regression", linear_scores),

        ("LightGBM", classifier_scores),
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

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    image = None
    for ax, (name, alerts) in zip(axes.flat, (
        ("Linear regression", linear_alerts),

        ("LightGBM", classifier_alerts),
        ("Rule baseline", rule_alerts),
    )):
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
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8)
    fig.suptitle("Stock-out risk confusion matrices")
    fig.savefig(
        figures_dir / "risk_confusion_matrix.png",
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

def _metric_row(
    name: str,
    labels: np.ndarray,
    alerts: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    return {
        "model": name,
        "positive_rate": float(labels.mean()),
        "alert_rate": float(alerts.mean()),
        "precision": float(precision_score(labels, alerts, zero_division=0)),
        "recall": float(recall_score(labels, alerts, zero_division=0)),
        "f1": float(f1_score(labels, alerts, zero_division=0)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "threshold": threshold,
    }

def _best_f1_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Choose the observed score threshold with best validation F1."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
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

def _build_recommendations(
    daily: pd.DataFrame,
    policy: pd.DataFrame,
    segments: pd.DataFrame,
    profiles: pd.DataFrame,
    model: Any,
    threshold: float,
) -> tuple[pd.DataFrame, list[tuple[str, dict[str, Any], list[str]]]]:
    """Infer last-day recommendations from simulator, policy, segment, and linear facts."""
    last_day = int(daily["d_num"].max())
    state = daily.loc[daily["d_num"] == last_day].copy()
    missing_policy_columns = [
        column
        for column in ("ROP", "Q", "SS", "EOQ")
        if column not in state.columns
    ]
    if missing_policy_columns:
        state = state.merge(
            policy[["id", *missing_policy_columns]],
            on="id",
            how="left",
            validate="one_to_one",
        )
    state = state.merge(
        segments[["id", "abc", "xyz", "cluster"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    state = state.merge(
        profiles[["cluster", "cluster_name"]],
        on="cluster",
        how="left",
        validate="many_to_one",
    )
    scores = score(model, state)
    state["linear_risk_score"] = scores * 100
    state["linear_risk_label"] = levels(scores, threshold)

    records = []
    critical_a_traces = []
    for row in state.itertuples(index=False):
        abc = getattr(row, "abc")
        xyz = getattr(row, "xyz")
        facts = {
            "id": str(row.id),
            "stock": float(row.on_hand),
            "on_hand": float(row.on_hand),
            "inventory_position": float(row.inventory_position),
            "ROP": float(row.ROP),
            "EOQ": float(row.EOQ),
            "Q": float(row.Q),
            "SS": float(row.SS),
            "pending_quantity": float(row.pending_quantity),
            "pending_order": float(row.pending_quantity) > 0,
            "abc": str(abc) if pd.notna(abc) else "",
            "xyz": str(xyz) if pd.notna(xyz) else "",
            "cluster_name": (
                str(row.cluster_name)
                if pd.notna(row.cluster_name)
                else "Unsegmented"
            ),
            "supplier_risk": float(row.supplier_delay_risk),
            "linear_risk_score": float(row.linear_risk_score),
            "linear_risk_label": str(row.linear_risk_label),
        }
        inferred, trace = infer(facts)
        records.append({
            "id": str(row.id),
            "cluster_name": facts["cluster_name"],
            "abc": facts["abc"] or pd.NA,
            "xyz": facts["xyz"] or pd.NA,
            "risk_score": facts["linear_risk_score"],
            "risk_label": facts["linear_risk_label"],

            "fired_rules": "; ".join(trace),
            "actions": "; ".join(inferred.get("actions", [])),
        })
        if facts["linear_risk_label"] == "CRITICAL" and facts["abc"] == "A":
            critical_a_traces.append((facts["id"], facts, trace))
    return pd.DataFrame(records), critical_a_traces

def _validation_linear_scores(
    demand: pd.DataFrame,
    project_config: dict,
    shipping_data: pd.DataFrame,
    calendar_path: Path,
) -> tuple[Any, np.ndarray, np.ndarray]:
    """Fit on earlier days and select the alert cutoff on later validation days."""

    validation_window = (1100, 1703)
    train_policy = calculate_classical_policy(
        demand,
        project_config,
        as_of_day=1099,
    )
    train_daily, _ = simulate(
        train_policy,
        demand,
        validation_window,
        np.random.default_rng(int(project_config["seed"])),
        config=project_config,
    )
    train_features = build_risk_features(
        train_daily,
        demand,
        train_policy,
        shipping_data,
        calendar_path,
    )
    labelled = add_stockout_labels(train_features, validation_window)
    validation = labelled.loc[
        labelled["d_num"].between(1521, 1696)
    ].copy()
    if validation.empty:
        raise ValueError("Validation window 1521–1696 contains no labelled rows")
    model = train(labelled)
    return model, validation["stockout_next_7"].to_numpy(dtype=np.int8), score(model, validation)

def run_step9(config: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the held-out risk set and produce last-day knowledge-base recommendations."""
    started = time.perf_counter()
    project_config = config or load_config()
    processed_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    tables_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    figures_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "figures"
    models_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "models"
    for directory in (processed_dir, tables_dir, figures_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    daily_path = processed_dir / "classical_simulation_daily.parquet"
    prediction_path = processed_dir / "risk_predictions.parquet"
    policy_path = tables_dir / "classical_policy.csv"
    segments_path = processed_dir / "segments.parquet"
    profiles_path = tables_dir / "segment_profiles.csv"
    required_paths = (
        daily_path,
        prediction_path,
        policy_path,
        segments_path,
        profiles_path,
        processed_dir / "m5_sample.parquet",
    )
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Step 9 requires completed Step 7–8 artifacts: " + ", ".join(missing)
        )

    demand = pd.read_parquet(processed_dir / "m5_sample.parquet")
    daily = pd.read_parquet(daily_path)
    predictions = pd.read_parquet(prediction_path)
    policy = pd.read_csv(policy_path)
    segments = pd.read_parquet(segments_path)
    profiles = pd.read_csv(profiles_path)
    shipping = load_shipping_data(project_config)
    calendar_path = (
        PROJECT_ROOT / project_config["paths"]["raw_m5"] / "calendar.csv"
    )
    feature_rows = build_risk_features(
        daily,
        demand,
        policy,
        shipping,
        calendar_path,
    )

    model, validation_labels, validation_scores = _validation_linear_scores(
        demand, project_config, shipping, calendar_path
    )
    linear_threshold = _best_f1_threshold(validation_labels, validation_scores)

    labelled_features = predictions.merge(
        feature_rows,
        on=["id", "d_num"],
        how="left",
        validate="one_to_one",
        suffixes=("", "_feature"),
    )
    linear_scores = score(model, labelled_features)

    labels = labelled_features["label"].to_numpy(dtype=np.int8)
    linear_alerts = linear_scores >= linear_threshold

    classifier_scores = labelled_features["risk_prob"].to_numpy(dtype=np.float64)
    classifier_alerts = labelled_features["alert"].to_numpy(dtype=bool)
    rule_alerts = (
        labelled_features["inventory_position"].to_numpy(dtype=np.float64)
        < (
            labelled_features["rolling_demand_mean_7"].to_numpy(dtype=np.float64)
            * 7.0
            + labelled_features["SS"].to_numpy(dtype=np.float64)
        )
    )
    metrics_path = tables_dir / "risk_metrics.csv"
    existing = pd.read_csv(metrics_path)
    baselines = existing[existing.model.isin(["Rule baseline", "LightGBM"])]
    result = _metric_row("Linear regression", labels, linear_alerts, linear_scores, linear_threshold)
    metrics = pd.concat([baselines, pd.DataFrame([result])], ignore_index=True)
    metrics.to_csv(metrics_path, index=False)
    _save_risk_figures(labels, linear_scores, linear_alerts, classifier_scores,
                       classifier_alerts, rule_alerts, figures_dir)
    joblib.dump({"model": model, "threshold": linear_threshold},
                models_dir / "linear_risk.joblib")
    recommendations, critical_a_traces = _build_recommendations(
        feature_rows, policy, segments, profiles, model, linear_threshold,
    )
    recommendations_path = tables_dir / "kb_recommendations.csv"
    recommendations.to_csv(recommendations_path, index=False)
    LOGGER.info("Risk metrics:\n%s", metrics.to_string(index=False))

    LOGGER.info("Saved risk metrics to %s", metrics_path)
    LOGGER.info("Saved knowledge-base recommendations to %s", recommendations_path)
    if critical_a_traces:
        item_id, facts, trace = critical_a_traces[0]
        LOGGER.info("Full knowledge-base trace for CRITICAL A-class item %s:", item_id)
        LOGGER.info("Initial facts: %s", facts)
        for rule_name in trace:
            rule = next(
                (rule for rule in (LINEAR_BRIDGE, *RULES) if rule.name == rule_name),
                None,
            )
            LOGGER.info(
                "%s — %s%s",
                rule_name,
                rule.text if rule else "Inferred conclusion.",
                f" [{rule.fol}]" if rule else "",
            )
    else:
        LOGGER.warning(
            "No CRITICAL A-class item was present on the final policy_eval day"
        )
    LOGGER.info("Step 9 runtime: %.2f seconds", time.perf_counter() - started)
    return metrics, recommendations

def main() -> None:
    """Run linear evaluation and forward-chaining recommendations."""
    run_step9()

if __name__ == "__main__":
    main()
