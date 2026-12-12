import numpy as np
import pandas as pd

from wildfire_pipeline import train
from wildfire_pipeline.features import CLUSTER_FEATURES
from wildfire_pipeline.train import KMeans, clustering_pipeline


def test_choose_clustering_prefers_stable_runs():
    results = pd.DataFrame(
        {
            "run_id": ["a", "b", "c", "d"],
            "n_clusters": [2, 3, 4, 6],
            "silhouette": [0.45, 0.30, 0.35, 0.60],
            "stability_ari": [1.00, 1.00, 0.95, 0.40],  # the best silhouette is unstable
            "smallest_cluster_share": [0.40, 0.20, 0.10, 0.08],
        }
    )
    # "a" has k = 2 (only wet against dry), "d" is unstable: "c" is chosen
    assert train.choose_clustering(results)["run_id"] == "c"


def test_choose_clustering_refuses_a_tiny_cluster():
    results = pd.DataFrame(
        {
            "run_id": ["a", "b"],
            "n_clusters": [3, 5],
            "silhouette": [0.30, 0.40],
            "stability_ari": [0.99, 0.99],
            "smallest_cluster_share": [0.20, 0.01],
        }
    )
    assert train.choose_clustering(results)["run_id"] == "a"


def test_clustering_pipeline_handles_a_constant_column_and_zero_rain():
    rng = np.random.default_rng(0)
    data = pd.DataFrame(rng.uniform(1, 10, (60, len(CLUSTER_FEATURES))), columns=CLUSTER_FEATURES)
    data["pr_sum7d"] = 0.0  # log(1 + 0) = 0, and a constant column must not break the scaling
    model = clustering_pipeline(KMeans(n_clusters=3, n_init=2, random_state=0))
    labels = model.fit_predict(data)
    assert set(labels) == {0, 1, 2}
    assert not np.isnan(model[:-1].transform(data)).any()
