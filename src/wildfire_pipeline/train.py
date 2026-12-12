"""Train and track the models of TP4 with MLflow.

python -m wildfire_pipeline.train classify     ignition: will a fire start here today?
python -m wildfire_pipeline.train cluster      types of fire weather, without the label

Build the full table first (python -m wildfire_pipeline.pipeline sequences --source kaggle).
Look at the runs with:  mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

import argparse
import logging
from itertools import combinations

import matplotlib
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    adjusted_rand_score,
    average_precision_score,
    davies_bouldin_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from wildfire_pipeline import features
from wildfire_pipeline.config import PROJECT_ROOT, load_config
from wildfire_pipeline.pipeline import SEQUENCES_NAME

logger = logging.getLogger("wildfire_pipeline")
matplotlib.use("Agg")  # figures are written to files, never shown on screen

TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
CLASSIFIER_NAME = "ignition-classifier"
CLUSTERING_NAME = "fire-weather-clusters"
SELECTION_METRIC = "roc_auc"  # does not depend on the share of ignitions (see README, TP4)
# MLflow saves scikit-learn models in a format that refuses unknown object types. We list the
# ones our models contain, because we created these files ourselves.
TRUSTED_TYPES = [
    "sklearn.tree._tree.Tree",
    "sklearn.ensemble._hist_gradient_boosting.binning._BinMapper",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
    "sklearn._loss.link.LogitLink",
    "sklearn._loss.link.Interval",
    "sklearn._loss.loss.HalfBinomialLoss",
    "sklearn._loss._loss.CyHalfBinomialLoss",
    "sklearn.neighbors._kd_tree.KDTree",
    "sklearn.metrics._dist_metrics.EuclideanDistance64",
    "numpy.log1p",
]
BALANCED = {"class_weight": "balanced"}  # ignitions are the minority in the training years

# name -> (estimator class, list of parameter sets to try)
CLASSIFIER_GRID = {
    "baseline": (DummyClassifier, [{"strategy": "prior"}]),
    "logistic_regression": (
        LogisticRegression,
        [{"C": 0.1, "max_iter": 2000, **BALANCED}, {"C": 10.0, "max_iter": 2000, **BALANCED}],
    ),
    "random_forest": (
        RandomForestClassifier,
        [
            # the parameters found by random search in the original project
            {"n_estimators": 100, "max_depth": 15, "min_samples_leaf": 50, "max_features": "sqrt"},
            {"n_estimators": 100, "max_depth": 6, "min_samples_leaf": 200, "max_features": "sqrt"},
        ],
    ),
    "hist_gradient_boosting": (
        HistGradientBoostingClassifier,
        [
            # the parameters found by random search in the original project
            {
                "max_iter": 200,
                "learning_rate": 0.0526,
                "max_leaf_nodes": 15,
                "min_samples_leaf": 20,
                "l2_regularization": 2.07,
            },
            {
                "max_iter": 800,
                "learning_rate": 0.026,
                "max_leaf_nodes": 127,
                "min_samples_leaf": 100,
                "l2_regularization": 0.0165,
            },
        ],  # fmt: skip
    ),
    # Exercise D: a fifth family. Distances need the scaler of the Pipeline.
    "k_neighbors": (
        KNeighborsClassifier,
        [{"n_neighbors": 50, "weights": "uniform"}, {"n_neighbors": 200, "weights": "distance"}],
    ),
}
for _name in ("random_forest", "hist_gradient_boosting"):
    for _params in CLASSIFIER_GRID[_name][1]:
        _params.update(BALANCED, random_state=42)

CLUSTER_COUNTS = [2, 3, 4, 5, 6, 7, 8]
STABILITY_SEEDS = [0, 1, 2, 3, 4]
SILHOUETTE_SAMPLE = 10_000  # silhouette costs n² distances: computed on a fixed sample


def load_sequences() -> pd.DataFrame:
    path = load_config().data_dir / "processed" / SEQUENCES_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the pipeline first (TP2).")
    table = pd.read_parquet(path)
    if len(table) < 10_000:
        logger.warning("only %d sequences: built from the frozen sample? Use --source kaggle.",
                       len(table))  # fmt: skip
    return table


def classification_metrics(y_true, y_pred, y_score) -> dict[str, float]:
    return {
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
    }


def log_confusion_matrix(y_true, y_pred, title: str) -> None:
    """Exercise E: save the confusion matrix of the test period as a picture of the run."""
    display = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=["no fire", "ignition"], cmap="Oranges", colorbar=False
    )
    display.ax_.set_title(title, fontsize=7)
    display.figure_.tight_layout()
    mlflow.log_figure(display.figure_, "confusion_matrix.png")
    plt.close(display.figure_)


def run_classification(sequences: pd.DataFrame, experiment: str = "ignition") -> pd.DataFrame:
    """Train every model of the grid, one MLflow run each. Returns one row per run."""
    config = load_config()
    train, test, _ = features.time_split(sequences, config.test_from, config.new_from)
    x_train, y_train = train[features.CLASSIFIER_FEATURES], train["ignition"]
    x_test, y_test = test[features.CLASSIFIER_FEATURES], test["ignition"]
    periods = {
        f"{name}_{key}": value
        for name, part in [("train", train), ("test", test)]
        for key, value in features.describe_period(part).items()
    }

    mlflow.set_experiment(experiment)
    results = []
    for name, (estimator_class, parameter_sets) in CLASSIFIER_GRID.items():
        for params in parameter_sets:
            with mlflow.start_run(run_name=name) as run:
                model = Pipeline(
                    [("scale", StandardScaler()), ("model", estimator_class(**params))]
                )
                model.fit(x_train, y_train)
                y_pred = model.predict(x_test)
                metrics = classification_metrics(y_test, y_pred, model.predict_proba(x_test)[:, 1])
                mlflow.log_params({"model": name, **params, **periods})
                mlflow.log_param("features", len(features.CLASSIFIER_FEATURES))
                mlflow.log_metrics(metrics)
                log_confusion_matrix(y_test, y_pred, title=f"{name} {params}")
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    signature=infer_signature(x_train.head(100), model.predict(x_train.head(100))),
                    input_example=x_train.head(3),
                    skops_trusted_types=TRUSTED_TYPES,
                )
                results.append({"run_id": run.info.run_id, "model": name, **params, **metrics})
                logger.info("%s %s roc_auc=%.3f pr_auc=%.3f f1=%.3f", name, params,
                            metrics["roc_auc"], metrics["pr_auc"], metrics["f1"])  # fmt: skip
    return pd.DataFrame(results)


def clustering_pipeline(model) -> Pipeline:
    """log(1 + rain totals), then standardise, then cluster: one object, saved together."""
    log_rain = ColumnTransformer(
        [("log_rain", FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
          features.RAIN_TOTALS)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )  # fmt: skip
    return Pipeline([("log_rain", log_rain), ("scale", StandardScaler()), ("model", model)])


# name -> function (n_clusters, seed) -> unfitted model. Both have a predict method, so a
# registered model can put a new day of a monitored site in one of its clusters.
CLUSTERING_ALGORITHMS = {
    "kmeans": lambda k, seed: KMeans(n_clusters=k, n_init=10, random_state=seed),
    # Exercise G: a Gaussian mixture allows clusters of different sizes and spreads.
    "gaussian_mixture": lambda k, seed: GaussianMixture(
        n_components=k, covariance_type="diag", n_init=3, random_state=seed
    ),
}


def stability(data: pd.DataFrame, n_clusters: int, algorithm: str = "kmeans") -> float:
    """Mean agreement (adjusted Rand index) between clusterings started from different seeds.

    1.0 means the same groups every time; values well below 1 mean the groups are fragile.
    """
    make = CLUSTERING_ALGORITHMS[algorithm]
    labelings = [
        clustering_pipeline(make(n_clusters, seed)).fit_predict(data) for seed in STABILITY_SEEDS
    ]
    return float(np.mean([adjusted_rand_score(a, b) for a, b in combinations(labelings, 2)]))


def run_clustering(sequences: pd.DataFrame, experiment: str = "fire-weather") -> pd.DataFrame:
    """Cluster the weather of the training years, for several algorithms and k.

    The label is never given to the clustering. Fitted on the training period only, so the
    test and the new periods can later be assigned to clusters learnt without them.
    """
    config = load_config()
    train, _, _ = features.time_split(sequences, config.test_from, config.new_from)
    data = train[features.CLUSTER_FEATURES].reset_index(drop=True)
    sample = np.random.default_rng(config.random_state).choice(
        len(data), min(SILHOUETTE_SAMPLE, len(data)), replace=False
    )

    mlflow.set_experiment(experiment)
    results = []
    for algorithm, make in CLUSTERING_ALGORITHMS.items():
        for n_clusters in CLUSTER_COUNTS:
            with mlflow.start_run(run_name=f"{algorithm}_k{n_clusters}") as run:
                model = clustering_pipeline(make(n_clusters, config.random_state))
                labels = model.fit_predict(data)
                scaled = model[:-1].transform(data)
                sizes = np.bincount(labels, minlength=n_clusters)
                metrics = {
                    "silhouette": silhouette_score(scaled[sample], labels[sample]),
                    "davies_bouldin": davies_bouldin_score(scaled, labels),
                    "stability_ari": stability(data, n_clusters, algorithm),
                    "smallest_cluster_share": float(sizes.min() / sizes.sum()),
                }
                mlflow.log_params(
                    {
                        "model": algorithm,
                        "n_clusters": n_clusters,
                        "rows": len(data),
                        **{f"train_{k}": v for k, v in features.describe_period(train).items()},
                    }
                )
                mlflow.log_metrics(metrics)
                mlflow.sklearn.log_model(
                    model,
                    name="model",
                    signature=infer_signature(data.head(100), labels[:100]),
                    input_example=data.head(3),
                    skops_trusted_types=TRUSTED_TYPES,
                )
                results.append(
                    {"run_id": run.info.run_id, "model": algorithm, "n_clusters": n_clusters,
                     **metrics}
                )  # fmt: skip
                logger.info(
                    "%s k=%d silhouette=%.3f davies_bouldin=%.3f stability=%.3f smallest=%.1f%%",
                    algorithm,
                    n_clusters,
                    metrics["silhouette"],
                    metrics["davies_bouldin"],
                    metrics["stability_ari"],
                    100 * metrics["smallest_cluster_share"],
                )
    return pd.DataFrame(results)


def choose_clustering(
    results: pd.DataFrame,
    min_stability: float = 0.9,
    min_share: float = 0.05,
    min_clusters: int = 3,
):
    """Best silhouette among the runs that are stable, have no tiny cluster and k >= 3.

    k = 2 only separates wet from dry weather, which the rain totals already say: the
    original project set the same rule.
    """
    admissible = results[
        (results["stability_ari"] >= min_stability)
        & (results["smallest_cluster_share"] >= min_share)
        & (results["n_clusters"] >= min_clusters)
    ]
    pool = admissible if not admissible.empty else results
    return pool.sort_values("silhouette", ascending=False).iloc[0]


def register(run_id: str, name: str) -> int:
    """Put the model of this run in the registry. Returns its version number."""
    version = mlflow.register_model(f"runs:/{run_id}/model", name)
    return int(version.version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and track the TP4 models.")
    parser.add_argument("task", choices=["classify", "cluster"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    mlflow.set_tracking_uri(TRACKING_URI)
    sequences = load_sequences()

    if args.task == "classify":
        results = run_classification(sequences)
        best = results.sort_values(SELECTION_METRIC, ascending=False).iloc[0]
        version = register(best["run_id"], CLASSIFIER_NAME)
        logger.info("registered %s version %d: %s (roc_auc=%.3f, pr_auc=%.3f)",
                    CLASSIFIER_NAME, version, best["model"], best["roc_auc"],
                    best["pr_auc"])  # fmt: skip
    else:
        results = run_clustering(sequences)
        best = choose_clustering(results)
        version = register(best["run_id"], CLUSTERING_NAME)
        logger.info("registered %s version %d: %s k=%d (silhouette=%.3f)",
                    CLUSTERING_NAME, version, best["model"], best["n_clusters"],
                    best["silhouette"])  # fmt: skip


if __name__ == "__main__":
    main()
