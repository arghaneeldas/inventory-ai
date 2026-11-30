"""Leakage-safe ABC-XYZ and K-means item segmentation."""

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import PROJECT_ROOT, load_config


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

SEGMENT_FEATURES = [
    "mean_daily_demand",
    "cv_weekly_demand",
    "pct_zero_days",
    "adi",
    "trend_slope",
    "mean_price",
]


def _item_features(frame: pd.DataFrame, start_day: int, end_day: int) -> pd.DataFrame:
    """Calculate six item-level numeric features on a complete daily grid."""
    days = end_day - start_day + 1
    if days <= 0 or days % 7:
        raise ValueError("Segmentation window must contain a positive whole number of weeks")

    eligible_items = (
        frame.loc[frame["d_num"] <= end_day, "id"]
        .astype(str)
        .drop_duplicates()
        .sort_values()
        .tolist()
    )
    item_positions = {item_id: position for position, item_id in enumerate(eligible_items)}
    daily_sales = np.zeros((len(eligible_items), days), dtype=np.float64)
    window = frame.loc[frame["d_num"].between(start_day, end_day)].copy()
    window["id"] = window["id"].astype(str)
    window["item_position"] = window["id"].map(item_positions)
    window = window.dropna(subset=["item_position"])
    row_indices = window["item_position"].to_numpy(dtype=np.int32)
    day_indices = window["d_num"].to_numpy(dtype=np.int32) - start_day
    daily_sales[row_indices, day_indices] = window["sales"].to_numpy(dtype=np.float64)

    weeks = daily_sales.reshape(len(eligible_items), days // 7, 7).sum(axis=2)
    weekly_mean = weeks.mean(axis=1)
    weekly_std = weeks.std(axis=1, ddof=0)
    cv_weekly = np.divide(
        weekly_std,
        weekly_mean,
        out=np.zeros_like(weekly_std),
        where=weekly_mean > 0,
    )
    mean_daily = daily_sales.mean(axis=1)
    pct_zero = (daily_sales == 0).mean(axis=1)

    week_positions = np.arange(weeks.shape[1], dtype=np.float64)
    centered_x = week_positions - week_positions.mean()
    slope = (
        (weeks - weeks.mean(axis=1, keepdims=True)) @ centered_x
        / np.square(centered_x).sum()
    )
    normalized_slope = np.divide(
        slope,
        weekly_mean,
        out=np.zeros_like(slope),
        where=weekly_mean > 0,
    )

    adi = np.full(len(eligible_items), float(days), dtype=np.float64)
    for position, item_sales in enumerate(daily_sales):
        nonzero_days = np.flatnonzero(item_sales > 0)
        if len(nonzero_days) > 1:
            adi[position] = float(np.diff(nonzero_days).mean())

    window["revenue"] = window["sales"] * window["sell_price"]
    revenue_by_item = window.groupby("id", observed=True)["revenue"].sum()
    mean_price_by_item = window.groupby("id", observed=True)["sell_price"].mean()

    features = pd.DataFrame({
        "id": eligible_items,
        "mean_daily_demand": mean_daily,
        "cv_weekly_demand": cv_weekly,
        "pct_zero_days": pct_zero,
        "adi": adi,
        "trend_slope": normalized_slope,
        "mean_price": [
            float(mean_price_by_item.get(item_id, 0.0))
            for item_id in eligible_items
        ],
        "revenue": [
            float(revenue_by_item.get(item_id, 0.0))
            for item_id in eligible_items
        ],
        "total_sales": daily_sales.sum(axis=1),
    })
    return features


def _assign_abc_xyz(features: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Assign revenue ABC classes and weekly-demand XYZ classes."""
    result = features.copy()
    abc_a_cut, abc_b_cut = config["segmentation"]["abc_cuts"]
    xyz_x_cut, xyz_y_cut = config["segmentation"]["xyz_cuts"]

    ranked = result.sort_values(
        ["revenue", "id"],
        ascending=[False, True],
        kind="stable",
    )
    total_revenue = float(ranked["revenue"].sum())
    cumulative_share = (
        ranked["revenue"].cumsum() / total_revenue
        if total_revenue > 0
        else pd.Series(1.0, index=ranked.index)
    )
    abc = pd.Series("C", index=ranked.index, dtype="object")
    abc.loc[cumulative_share <= abc_a_cut] = "A"
    abc.loc[
        (cumulative_share > abc_a_cut)
        & (cumulative_share <= abc_b_cut)
    ] = "B"
    abc.loc[ranked["total_sales"] <= 0] = "C"
    result["abc"] = abc.reindex(result.index).to_numpy()

    xyz = np.select(
        [
            result["cv_weekly_demand"] < xyz_x_cut,
            result["cv_weekly_demand"] < xyz_y_cut,
        ],
        ["X", "Y"],
        default="Z",
    )
    xyz[result["total_sales"].to_numpy() <= 0] = "Z"
    result["xyz"] = xyz
    return result


def _name_clusters(profiles: pd.DataFrame) -> dict[int, str]:
    """Assign profile-based cluster names in the requested priority order."""
    remaining = set(profiles["cluster"].astype(int))
    names: dict[int, str] = {}
    rules = [
        ("mean_daily_demand", "Top sellers", False),
        ("mean_price", "Premium mid-sellers", False),
        ("pct_zero_days", "Rare sellers", False),
        ("trend_slope", "Declining / erratic", True),
    ]

    for metric, name, ascending in rules:
        if not remaining:
            break
        candidate = (
            profiles.loc[profiles["cluster"].isin(remaining)]
            .sort_values([metric, "cluster"], ascending=[ascending, True])
            .iloc[0]
        )
        cluster = int(candidate["cluster"])
        names[cluster] = name
        remaining.remove(cluster)

    if remaining:
        remainder = (
            profiles.loc[profiles["cluster"].isin(remaining)]
            .sort_values(
                ["mean_daily_demand", "cluster"],
                ascending=[False, True],
            )
        )
        first_cluster = int(remainder.iloc[0]["cluster"])
        names[first_cluster] = "Regular sellers"
        remaining.remove(first_cluster)
    if remaining:
        remainder = (
            profiles.loc[profiles["cluster"].isin(remaining)]
            .sort_values(
                ["mean_daily_demand", "cluster"],
                ascending=[False, True],
            )
        )
        for row in remainder.itertuples(index=False):
            names[int(row.cluster)] = "Slow movers"
    return names


def _save_plots(
    features: pd.DataFrame,
    score_rows: list[dict],
    cross_tab: pd.DataFrame,
    figures_dir,
) -> None:
    """Save elbow, silhouette, PCA scatter, and ABC-XYZ heatmap figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    scores = pd.DataFrame(score_rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(scores["k"], scores["inertia"], marker="o")
    ax.set(title="K-means elbow", xlabel="Number of clusters (k)", ylabel="Inertia")
    fig.tight_layout()
    fig.savefig(figures_dir / "segment_elbow.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(scores["k"], scores["silhouette"], marker="o")
    ax.set(title="K-means silhouette scores", xlabel="Number of clusters (k)", ylabel="Silhouette")
    fig.tight_layout()
    fig.savefig(figures_dir / "segment_silhouette.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    sns.scatterplot(
        data=features,
        x="pc1",
        y="pc2",
        hue="cluster_name",
        palette="tab10",
        s=45,
        ax=ax,
    )
    ax.set(title="Item segments (PCA)", xlabel="PC1", ylabel="PC2")
    fig.tight_layout()
    fig.savefig(figures_dir / "segment_clusters_pca.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(
        cross_tab.reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0),
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax,
    )
    ax.set(title="ABC × XYZ item counts", xlabel="XYZ class", ylabel="ABC class")
    fig.tight_layout()
    fig.savefig(figures_dir / "abc_xyz_heatmap.png", dpi=150)
    plt.close(fig)


def segment_items(
    frame: pd.DataFrame,
    config: dict,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    """Build segments, cluster profiles, and score/cross-tab diagnostics."""
    start_day = int(config["segmentation"]["window_start"])
    end_day = int(config["segmentation"]["window_end"])
    source = frame.loc[frame["d_num"] <= end_day].copy()
    if source.empty:
        raise ValueError("No item data is available before the segmentation cutoff")

    features = _assign_abc_xyz(
        _item_features(source, start_day, end_day),
        config,
    )
    x_values = features[SEGMENT_FEATURES].replace([np.inf, -np.inf], np.nan)
    x_values = x_values.fillna(x_values.median()).fillna(0.0)
    scaled = StandardScaler().fit_transform(x_values)

    item_count = len(features)
    k_min, k_max = map(int, config["segmentation"]["k_range"])
    k_values = range(max(2, k_min), min(k_max, item_count - 1) + 1)
    score_rows = []
    for k in k_values:
        estimator = KMeans(
            n_clusters=k,
            random_state=int(config["seed"]),
            n_init=10,
        )
        cluster_labels = estimator.fit_predict(scaled)
        score_rows.append({
            "k": k,
            "inertia": float(estimator.inertia_),
            "silhouette": float(silhouette_score(scaled, cluster_labels)),
        })
    if not score_rows:
        raise ValueError("Not enough items to evaluate the configured K-means range")
    scores = pd.DataFrame(score_rows)
    chosen_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    kmeans = KMeans(
        n_clusters=chosen_k,
        random_state=int(config["seed"]),
        n_init=10,
    )
    features["cluster"] = kmeans.fit_predict(scaled).astype("int16")

    pca = PCA(n_components=2)
    coordinates = pca.fit_transform(scaled)
    features["pc1"] = coordinates[:, 0].astype("float32")
    features["pc2"] = coordinates[:, 1].astype("float32")

    profiles = (
        features.groupby("cluster", observed=True)
        .agg(
            item_count=("id", "size"),
            **{feature: (feature, "mean") for feature in SEGMENT_FEATURES},
            share_A=("abc", lambda values: float((values == "A").mean())),
            share_Z=("xyz", lambda values: float((values == "Z").mean())),
        )
        .reset_index()
    )
    cluster_names = _name_clusters(profiles)
    features["cluster_name"] = features["cluster"].map(cluster_names)
    profiles["cluster_name"] = profiles["cluster"].map(cluster_names)
    cross_tab = pd.crosstab(
        features["abc"],
        features["xyz"],
    ).reindex(index=["A", "B", "C"], columns=["X", "Y", "Z"], fill_value=0)

    cluster_cross_tab = pd.crosstab(
        features["abc"] + features["xyz"],
        features["cluster"],
    ).reindex(
        index=[f"{abc}{xyz}" for abc in "ABC" for xyz in "XYZ"],
        columns=sorted(features["cluster"].unique()),
        fill_value=0,
    )

    segment_columns = [
        "id",
        "abc",
        "xyz",
        "cluster",
        "pc1",
        "pc2",
        *SEGMENT_FEATURES,
    ]
    return (
        features[segment_columns].copy(),
        profiles,
        scores,
        cross_tab,
        cluster_cross_tab,
        features,
    )


def run_segmentation(
    config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run leakage-safe segmentation and save all requested outputs."""
    project_config = config or load_config()
    input_path = PROJECT_ROOT / project_config["paths"]["processed"] / "m5_sample.parquet"
    frame = pd.read_parquet(input_path)
    segments, profiles, scores, cross_tab, cluster_cross_tab, plot_data = segment_items(
        frame,
        project_config,
    )

    processed_dir = PROJECT_ROOT / project_config["paths"]["processed"]
    table_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "tables"
    figure_dir = PROJECT_ROOT / project_config["paths"]["outputs"] / "figures"
    processed_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    segments.to_parquet(processed_dir / "segments.parquet", index=False)
    profiles.to_csv(table_dir / "segment_profiles.csv", index=False)
    _save_plots(
        plot_data,
        scores.to_dict("records"),
        cross_tab,
        figure_dir,
    )

    chosen_k = int(scores.loc[scores["silhouette"].idxmax(), "k"])
    LOGGER.info(
        "Segmentation window d_%d-d_%d; items=%d; chosen k=%d",
        project_config["segmentation"]["window_start"],
        project_config["segmentation"]["window_end"],
        len(segments),
        chosen_k,
    )
    LOGGER.info("Silhouette scores:\n%s", scores[["k", "silhouette"]].to_string(index=False))
    LOGGER.info("ABC × XYZ counts:\n%s", cross_tab.to_string())
    LOGGER.info("Cluster profiles:\n%s", profiles.to_string(index=False))
    LOGGER.info("ABC-XYZ × cluster:\n%s", cluster_cross_tab.to_string())
    LOGGER.info("Saved segment table to %s", processed_dir / "segments.parquet")
    LOGGER.info("Saved cluster profiles to %s", table_dir / "segment_profiles.csv")
    return segments, profiles, scores


def main() -> None:
    """Run item segmentation."""
    run_segmentation()


if __name__ == "__main__":
    main()
