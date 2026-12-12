"""Exercise F of TP4: what are the clusters?

python -m wildfire_pipeline.describe_clusters

Loads the registered clustering and the k-means runs with k = 3 and k = 6, describes each
group in the units of the data, crosses the groups with the season, and only then looks at
the share of ignitions in each group. Figures are saved in reports/.
Run `python -m wildfire_pipeline.train cluster` first.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from wildfire_pipeline import features  # noqa: E402
from wildfire_pipeline.config import PROJECT_ROOT, load_config  # noqa: E402
from wildfire_pipeline.train import CLUSTERING_NAME, TRACKING_URI, load_sequences  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
SEASONS = {12: "hiver", 1: "hiver", 2: "hiver", 3: "printemps", 4: "printemps", 5: "printemps",
           6: "été", 7: "été", 8: "été", 9: "automne", 10: "automne", 11: "automne"}  # fmt: skip


def describe(model, train: pd.DataFrame, title: str, filename: str) -> pd.DataFrame:
    data = train[features.CLUSTER_FEATURES]
    labels = pd.Series(model.predict(data), index=train.index, name="cluster")
    season = pd.to_datetime(train["date_ref"]).dt.month.map(SEASONS).rename("season")

    profile = data.groupby(labels).mean()
    profile["share"] = labels.value_counts(normalize=True).sort_index()
    profile["ignition_rate"] = train["ignition"].groupby(labels).mean()  # looked at last
    print(f"\n=== {title}\n{profile.round(2).to_string()}")
    print(f"\nshare of each season in each cluster\n"
          f"{pd.crosstab(labels, season, normalize='index').round(2).to_string()}")  # fmt: skip

    # standardised centres: how far each cluster is from the average weather, in std units
    centres = (profile[features.CLUSTER_FEATURES] - data.mean()) / data.std()
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(13, 0.6 * len(profile) + 2.5), gridspec_kw={"width_ratios": [4, 1]}
    )
    image = left.imshow(centres.to_numpy(), cmap="coolwarm", vmin=-2, vmax=2, aspect="auto")
    left.set_xticks(range(len(features.CLUSTER_FEATURES)), features.CLUSTER_FEATURES, rotation=45)
    left.set_yticks(range(len(profile)), [f"cluster {c}" for c in profile.index])
    for (i, j), value in np.ndenumerate(centres.to_numpy()):
        left.text(j, i, f"{value:.1f}", ha="center", va="center", fontsize=8)
    left.set_title(f"{title}: centre of each cluster (standard deviations from the mean)")
    fig.colorbar(image, ax=left, fraction=0.03)
    right.barh(range(len(profile)), profile["ignition_rate"], color="#C8553D")
    right.axvline(train["ignition"].mean(), color="black", ls="--", lw=1, label="all")
    right.set_yticks(range(len(profile)), [])
    right.invert_yaxis()
    right.set_xlabel("share of ignitions")
    right.legend(fontsize=8)
    fig.tight_layout()
    REPORTS.mkdir(exist_ok=True)
    fig.savefig(REPORTS / filename, dpi=120)
    plt.close(fig)
    return profile


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    config = load_config()
    train, _, _ = features.time_split(load_sequences(), config.test_from, config.new_from)

    registered = mlflow.sklearn.load_model(f"models:/{CLUSTERING_NAME}/latest")
    final = registered[-1]
    k = getattr(final, "n_clusters", None) or final.n_components
    title = f"Registered clustering ({type(final).__name__}, k = {k})"
    describe(registered, train, title, "clusters_registered.png")

    for other in (3, 6):
        runs = mlflow.search_runs(
            experiment_names=["fire-weather"],
            filter_string=f"params.model = 'kmeans' and params.n_clusters = '{other}'",
            order_by=["start_time DESC"],
        )
        run_id = runs.iloc[0]["run_id"]
        model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")
        describe(model, train, f"k-means, k = {other} (run {run_id[:8]})", f"clusters_k{other}.png")


if __name__ == "__main__":
    main()
