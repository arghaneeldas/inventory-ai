"""Genetic search and out-of-sample evaluation for cluster inventory policies."""

import logging
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pygad
from scipy.stats import norm

from src.classical_policy import calculate_classical_policy
from src.config import PROJECT_ROOT, load_config
from src.simulator import (
    SimContext,
    prepare_sim_context,
    simulate,
    simulate_totals,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)
_FITNESS_CONTEXT: dict[str, Any] | None = None
GENE_SEED_Z = 1.645
GENE_SEED_Q_DAYS = 28.0
FITNESS_SEEDS = (42, 43, 44)
EVALUATION_SEEDS = (42, 43, 44, 45, 46)
PARALLEL_WORKERS = 4


def build_policy_from_stats(
    stats: pd.DataFrame,
    segments: pd.DataFrame,
    genes: dict[int, tuple[float, float]] | None = None,
    *,
    default_z: float = GENE_SEED_Z,
    default_q_days: float = GENE_SEED_Q_DAYS,
    use_abc_service_levels: bool = False,
    apply_supplier_kb: bool = False,
    classical_order_quantity: bool = False,
) -> pd.DataFrame:
    """Create item-level ROP/Q from as-of statistics and optional cluster genes."""
    required = {
        "id",
        "d_bar",
        "sigma_d",
        "L",
        "sigma_L",
        "supplier_delay_risk",
        "EOQ",
    }
    missing = required.difference(stats.columns)
    if missing:
        raise ValueError(f"Policy statistics missing columns: {sorted(missing)}")
    segment_columns = segments[["id", "cluster", "abc"]].drop_duplicates("id")
    frame = stats.merge(
        segment_columns,
        on="id",
        how="left",
        validate="one_to_one",
    )
    cluster = frame["cluster"].fillna(-1).astype(int)

    if use_abc_service_levels:
        service_z = {
            "A": float(norm.ppf(0.98)),
            "B": float(norm.ppf(0.95)),
            "C": float(norm.ppf(0.90)),
        }
        z_values = frame["abc"].map(service_z).fillna(default_z).to_numpy(
            dtype=np.float64
        )
    elif genes is None:
        z_values = np.full(len(frame), default_z, dtype=np.float64)
    else:
        z_by_cluster = {key: value[0] for key, value in genes.items()}
        z_values = cluster.map(z_by_cluster).fillna(default_z).to_numpy(
            dtype=np.float64
        )

    if genes is None:
        q_days = np.full(len(frame), default_q_days, dtype=np.float64)
    else:
        q_by_cluster = {key: value[1] for key, value in genes.items()}
        q_days = cluster.map(q_by_cluster).fillna(default_q_days).to_numpy(
            dtype=np.float64
        )

    d_bar = frame["d_bar"].to_numpy(dtype=np.float64)
    sigma_d = frame["sigma_d"].to_numpy(dtype=np.float64)
    lead_time = frame["L"].to_numpy(dtype=np.float64)
    sigma_lead_time = frame["sigma_L"].to_numpy(dtype=np.float64)
    variance = (
        lead_time * np.square(sigma_d)
        + np.square(d_bar) * np.square(sigma_lead_time)
    )
    safety_stock = z_values * np.sqrt(np.maximum(variance, 0.0))
    supplier_risk = frame["supplier_delay_risk"].to_numpy(dtype=np.float64)
    if apply_supplier_kb:
        safety_stock *= np.where(supplier_risk > 0.5, 1.2, 1.0)

    if classical_order_quantity:
        shelf_cap = np.ceil(28.0 * d_bar)
        quantity = np.maximum(
            1,
            np.minimum(frame["EOQ"].to_numpy(dtype=np.float64), shelf_cap),
        )
    else:
        quantity = np.maximum(1, np.ceil(q_days * d_bar))

    return pd.DataFrame({
        "id": frame["id"].astype(str),
        "d_bar": d_bar.astype("float32"),
        "sigma_d": sigma_d.astype("float32"),
        "L": lead_time.astype("float32"),
        "sigma_L": sigma_lead_time.astype("float32"),
        "supplier_delay_risk": supplier_risk.astype("float32"),
        "SS": safety_stock.astype("float32"),
        "ROP": (d_bar * lead_time + safety_stock).astype("float32"),
        "EOQ": frame["EOQ"].to_numpy(dtype=np.float32),
        "Q": quantity.astype("int32"),
    })


def _genes_from_solution(
    solution: np.ndarray,
    clusters: list[int],
    z_range: tuple[float, float] = (0.0, 3.0),
    q_days_range: tuple[float, float] = (7.0, 56.0),
) -> dict[int, tuple[float, float]]:
    values = np.asarray(solution, dtype=np.float64)
    if values.size != 2 * len(clusters):
        raise ValueError(
            f"Expected {2 * len(clusters)} genes, got {values.size}"
        )
    return {
        cluster_id: (
            float(np.clip(values[2 * index], *z_range)),
            float(np.clip(values[2 * index + 1], *q_days_range)),
        )
        for index, cluster_id in enumerate(clusters)
    }


def _fitness_value(
    total_cost: float,
    fill_rate: float,
    penalty: float,
) -> float:
    return -(
        total_cost
        + penalty * max(0.0, 0.95 - fill_rate)
    )


def ga_fitness_function(
    ga_instance: pygad.GA,
    solution: np.ndarray,
    solution_idx: int,
) -> float:
    """PyGAD 3-compatible deterministic fitness callback."""
    del ga_instance, solution_idx
    context = _FITNESS_CONTEXT
    if context is None:
        raise RuntimeError("GA fitness context has not been initialized")
    genes = _genes_from_solution(
        solution,
        context["clusters"],
        context["z_range"],
        context["q_days_range"],
    )
    policy = build_policy_from_stats(
        context["stats"],
        context["segments"],
        genes,
    )
    sim_context: SimContext = context["sim_context"]
    policy_by_id = policy.set_index("id").reindex(sim_context.item_ids)
    if policy_by_id[["ROP", "Q"]].isna().any().any():
        raise ValueError("GA policy does not cover every prepared simulation item")
    reorder_points = policy_by_id["ROP"].to_numpy(dtype=np.float32)
    order_quantities = policy_by_id["Q"].to_numpy(dtype=np.int32)
    scores = []
    for seed_index in range(len(sim_context.seeds)):
        total_cost, fill_rate, _, _ = simulate_totals(
            sim_context,
            reorder_points,
            order_quantities,
            seed_index,
        )
        scores.append(_fitness_value(
            total_cost,
            fill_rate,
            float(context["fill_rate_penalty"]),
        ))
    return float(np.mean(scores))


def _initial_population(
    population: int,
    clusters: list[int],
    seed: int,
    z_range: tuple[float, float],
    q_days_range: tuple[float, float],
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    initial = np.empty((population, len(clusters) * 2), dtype=np.float64)
    initial[:, 0::2] = rng.uniform(*z_range, size=(population, len(clusters)))
    initial[:, 1::2] = rng.uniform(*q_days_range, size=(population, len(clusters)))
    initial[0, :] = np.tile([GENE_SEED_Z, GENE_SEED_Q_DAYS], len(clusters))
    return initial


def benchmark_prepared_context(
    context: SimContext,
    stats: pd.DataFrame,
    segments: pd.DataFrame,
) -> float:
    """Run and time one seeded policy using the prepared numpy context."""
    policy = build_policy_from_stats(stats, segments)
    policy_by_id = policy.set_index("id").reindex(context.item_ids)
    if policy_by_id[["ROP", "Q"]].isna().any().any():
        raise ValueError("Benchmark policy does not cover every prepared item")
    started = time.perf_counter()
    total_cost, fill_rate, stockout_days, average_inventory = simulate_totals(
        context,
        policy_by_id["ROP"].to_numpy(dtype=np.float32),
        policy_by_id["Q"].to_numpy(dtype=np.int32),
        0,
    )
    elapsed = time.perf_counter() - started
    LOGGER.info(
        "GA numpy benchmark: one simulation took %.3f seconds; fill_rate=%.6f, "
        "stockout_days=%d, average_inventory=%.3f, total_cost=%.2f",
        elapsed,
        fill_rate,
        stockout_days,
        average_inventory,
        total_cost,
    )
    return elapsed


def _run_ga(
    sim_context: SimContext,
    stats: pd.DataFrame,
    segments: pd.DataFrame,
    profiles: pd.DataFrame,
    config: dict,
    generations: int,
    population: int,
) -> tuple[dict[int, tuple[float, float]], pd.DataFrame, float]:
    global _FITNESS_CONTEXT
    clusters = sorted(int(value) for value in profiles["cluster"].unique())
    if not clusters:
        raise ValueError("No K-means clusters are available for GA genes")
    parents = min(
        int(config["ga"].get("parents_mating", max(2, population // 2))),
        population,
    )
    gene_space = []
    z_range = tuple(float(value) for value in config["ga"]["z_range"])
    q_days_range = tuple(float(value) for value in config["ga"]["q_days_range"])
    for _ in clusters:
        gene_space.extend([
            {"low": z_range[0], "high": z_range[1]},
            {"low": q_days_range[0], "high": q_days_range[1]},
        ])
    _FITNESS_CONTEXT = {
        "stats": stats,
        "segments": segments,
        "sim_context": sim_context,
        "fill_rate_penalty": float(config["ga"]["fill_rate_penalty"]),
        "clusters": clusters,
        "z_range": z_range,
        "q_days_range": q_days_range,
    }
    history: list[dict[str, float | int]] = []

    def on_generation(ga_instance: pygad.GA) -> None:
        best_fitness = float(ga_instance.best_solution()[1])
        history.append({
            "generation": int(ga_instance.generations_completed),
            "best_fitness": best_fitness,
        })
        if ga_instance.generations_completed % 20 == 0:
            LOGGER.info(
                "GA generation %d/%d; best fitness=%.2f",
                ga_instance.generations_completed,
                generations,
                best_fitness,
            )

    initial_population = _initial_population(
        population,
        clusters,
        int(config["seed"]),
        z_range,
        q_days_range,
    )
    ga_parameters = {
        "num_generations": generations,
        "num_parents_mating": parents,
        "fitness_func": ga_fitness_function,
        "initial_population": initial_population,
        "sol_per_pop": population,
        "num_genes": 2 * len(clusters),
        "gene_space": gene_space,
        "random_seed": int(config["seed"]),
        "mutation_percent_genes": int(config["ga"]["mutation_percent_genes"]),
        "on_generation": on_generation,
        "suppress_warnings": True,
    }

    def create_ga(parallel_processing: list[str | int] | None) -> pygad.GA:
        return pygad.GA(
            **ga_parameters,
            parallel_processing=parallel_processing,
        )

    simulator_logger = logging.getLogger("src.simulator")
    previous_level = simulator_logger.level
    simulator_logger.setLevel(logging.WARNING)
    started = time.perf_counter()
    try:
        try:
            ga = create_ga(["process", PARALLEL_WORKERS])
            ga.run()
        except Exception as process_error:
            LOGGER.exception(
                "Process-based GA failed; retrying serially: %s",
                process_error,
            )
            history.clear()
            ga = create_ga(None)
            ga.run()
        solution, best_fitness, _ = ga.best_solution()
        best_genes = _genes_from_solution(
            solution,
            clusters,
            z_range,
            q_days_range,
        )
        history_frame = pd.DataFrame(history)
        if history_frame.empty:
            raise RuntimeError("PyGAD completed without recording generation fitness")
    finally:
        simulator_logger.setLevel(previous_level)
        _FITNESS_CONTEXT = None
    elapsed = time.perf_counter() - started
    LOGGER.info(
        "GA completed %d generations x %d solutions in %.2f seconds; "
        "best fitness=%.2f",
        generations,
        population,
        elapsed,
        float(best_fitness),
    )
    return best_genes, history_frame, elapsed


def _policy_metrics(
    daily: pd.DataFrame,
    cluster_by_id: pd.Series,
    policy_name: str,
    seed: int,
) -> list[dict[str, Any]]:
    frame = daily.copy()
    frame["cluster_name"] = frame["id"].map(cluster_by_id).fillna("Unsegmented")
    groups = [("ALL", frame), *list(frame.groupby("cluster_name", observed=True))]
    results = []
    for cluster_name, group in groups:
        demand = float(group["demand"].sum())
        served = float(group["served"].sum())
        holding = float(group["holding_cost"].sum())
        ordering = float(group["ordering_cost"].sum())
        penalty = float(group["stockout_penalty_cost"].sum())
        results.append({
            "policy": policy_name,
            "seed": seed,
            "cluster_name": cluster_name,
            "fill_rate": served / demand if demand else 1.0,
            "stockout_days": int(group["stockout"].sum()),
            "average_inventory": float(group["on_hand"].mean()),
            "holding_cost": holding,
            "ordering_cost": ordering,
            "penalty_cost": penalty,
            "total_cost": holding + ordering + penalty,
        })
    return results


def _summarize_runs(runs: pd.DataFrame, group_columns: list[str]) -> pd.DataFrame:
    metric_columns = [
        "fill_rate",
        "stockout_days",
        "average_inventory",
        "holding_cost",
        "ordering_cost",
        "penalty_cost",
        "total_cost",
    ]
    grouped = runs.groupby(group_columns, observed=True)[metric_columns].agg(
        ["mean", "std"]
    )
    grouped.columns = [
        f"{metric}_{statistic}"
        for metric, statistic in grouped.columns.to_flat_index()
    ]
    return grouped.reset_index()


def _save_convergence(history: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["generation"], history["best_fitness"])
    ax.set(
        title="GA best fitness by generation",
        xlabel="Generation",
        ylabel="Best fitness",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "ga_convergence.png", dpi=150)
    plt.close(fig)


def _save_policy_chart(comparison: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(
        comparison["fill_rate_mean"],
        comparison["total_cost_mean"],
        xerr=comparison["fill_rate_std"].fillna(0),
        yerr=comparison["total_cost_std"].fillna(0),
        fmt="o",
        capsize=4,
    )
    for row in comparison.itertuples(index=False):
        ax.annotate(
            row.policy,
            (row.fill_rate_mean, row.total_cost_mean),
            xytext=(5, 5),
            textcoords="offset points",
        )
    ax.set(
        title="Policy cost vs fill rate (mean ± std, five seeds)",
        xlabel="Fill rate",
        ylabel="Total cost",
    )
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(figures_dir / "policy_cost_vs_fill.png", dpi=150)
    plt.close(fig)


def _save_best_genes(
    genes: dict[int, tuple[float, float]],
    profiles: pd.DataFrame,
    tables_dir: Path,
) -> pd.DataFrame:
    names = profiles.set_index("cluster")["cluster_name"].to_dict()
    rows = [
        {
            "cluster": cluster,
            "cluster_name": names[cluster],
            "z": z_value,
            "q_days": q_days,
        }
        for cluster, (z_value, q_days) in sorted(genes.items())
    ]
    result = pd.DataFrame(rows)
    result.to_csv(tables_dir / "ga_best_policy.csv", index=False)
    return result


def _evaluate_policies(
    demand: pd.DataFrame,
    stats: pd.DataFrame,
    segments: pd.DataFrame,
    profiles: pd.DataFrame,
    genes: dict[int, tuple[float, float]],
    config: dict,
    tables_dir: Path,
    figures_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Evaluate four policies on policy_eval with common seeds 42 through 46."""
    started = time.perf_counter()
    eval_window = tuple(int(day) for day in config["split"]["policy_eval"])
    cluster_names = profiles.set_index("cluster")["cluster_name"]
    cluster_by_id = (
        segments.set_index("id")["cluster"]
        .map(cluster_names)
        .rename("cluster_name")
    )
    policies = {
        "Classical": build_policy_from_stats(
            stats,
            segments,
            default_z=GENE_SEED_Z,
            default_q_days=28.0,
            classical_order_quantity=True,
        ),
        "Classical + KB": build_policy_from_stats(
            stats,
            segments,
            default_z=GENE_SEED_Z,
            default_q_days=28.0,
            use_abc_service_levels=True,
            apply_supplier_kb=True,
            classical_order_quantity=True,
        ),
        "GA": build_policy_from_stats(stats, segments, genes),
        "GA + KB": build_policy_from_stats(
            stats,
            segments,
            genes,
            apply_supplier_kb=True,
        ),
    }
    runs = []
    simulator_logger = logging.getLogger("src.simulator")
    previous_level = simulator_logger.level
    simulator_logger.setLevel(logging.WARNING)
    try:
        for policy_name, policy in policies.items():
            for seed in EVALUATION_SEEDS:
                daily, _ = simulate(
                    policy,
                    demand,
                    eval_window,
                    np.random.default_rng(seed),
                    config=config,
                )
                runs.extend(
                    _policy_metrics(daily, cluster_by_id, policy_name, seed)
                )
    finally:
        simulator_logger.setLevel(previous_level)

    run_frame = pd.DataFrame(runs)
    comparison = _summarize_runs(
        run_frame.loc[run_frame["cluster_name"] == "ALL"],
        ["policy"],
    )
    comparison_by_cluster = _summarize_runs(
        run_frame.loc[run_frame["cluster_name"] != "ALL"],
        ["policy", "cluster_name"],
    )
    comparison.to_csv(tables_dir / "policy_comparison.csv", index=False)
    comparison_by_cluster.to_csv(
        tables_dir / "policy_comparison_by_cluster.csv",
        index=False,
    )
    _save_policy_chart(comparison, figures_dir)
    return comparison, comparison_by_cluster, time.perf_counter() - started


def run_optimizer(
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tune cluster genes, then perform five-seed policy evaluation."""
    total_started = time.perf_counter()
    project_config = config or load_config()
    processed_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    tables_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    figures_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "figures"
    for directory in (tables_dir, figures_dir):
        directory.mkdir(parents=True, exist_ok=True)

    demand_path = processed_dir / "m5_sample.parquet"
    segments_path = processed_dir / "segments.parquet"
    profiles_path = tables_dir / "segment_profiles.csv"
    missing = [
        str(path)
        for path in (demand_path, segments_path, profiles_path)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "GA optimization requires processed demand and Step 8 segments: "
            + ", ".join(missing)
        )
    demand = pd.read_parquet(demand_path)
    segments = pd.read_parquet(segments_path)
    profiles = pd.read_csv(profiles_path)
    tune_window = tuple(int(day) for day in project_config["split"]["ga_tune"])
    tune_stats = calculate_classical_policy(
        demand,
        project_config,
        as_of_day=tune_window[0] - 1,
    )
    simulation_context = prepare_sim_context(
        demand,
        tune_window,
        FITNESS_SEEDS,
        project_config,
    )
    benchmark_seconds = benchmark_prepared_context(
        simulation_context,
        tune_stats,
        segments,
    )
    population = int(project_config["ga"]["population"])
    generations = int(project_config["ga"]["generations"])
    LOGGER.info(
        "Configured GA: %d generations x %d population; tuning seeds=%s",
        generations,
        population,
        FITNESS_SEEDS,
    )
    best_genes, history, ga_seconds = _run_ga(
        simulation_context,
        tune_stats,
        segments,
        profiles,
        project_config,
        generations,
        population,
    )
    history.to_csv(tables_dir / "ga_fitness_history.csv", index=False)
    _save_convergence(history, figures_dir)
    best_policy = _save_best_genes(best_genes, profiles, tables_dir)
    LOGGER.info("Best genes per cluster:\n%s", best_policy.to_string(index=False))

    eval_window = tuple(int(day) for day in project_config["split"]["policy_eval"])
    eval_stats = calculate_classical_policy(
        demand,
        project_config,
        as_of_day=eval_window[0] - 1,
    )
    comparison, comparison_by_cluster, evaluation_seconds = _evaluate_policies(
        demand,
        eval_stats,
        segments,
        profiles,
        best_genes,
        project_config,
        tables_dir,
        figures_dir,
    )
    LOGGER.info(
        "Policy comparison (mean ± std over seeds 42–46):\n%s",
        comparison.to_string(index=False),
    )
    LOGGER.info(
        "Per-cluster policy comparison:\n%s",
        comparison_by_cluster.to_string(index=False),
    )
    LOGGER.info(
        "Runtime seconds: simulation=%.3f; GA=%.2f; evaluation=%.2f; total=%.2f",
        benchmark_seconds,
        ga_seconds,
        evaluation_seconds,
        time.perf_counter() - total_started,
    )
    return comparison, comparison_by_cluster


def main() -> None:
    run_optimizer()


if __name__ == "__main__":
    main()
