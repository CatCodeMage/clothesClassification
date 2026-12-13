"""Train a model on the feature archives: one estimator per target, saved to models/<model>.pkl.

Usage: python -m train_features knn
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import AUGMENTED_MODELS, MODEL_NAMES, MODELS_DIR, TARGET_COLUMNS, features_for, features_path, labels_for, load_archive, predict_target, save_pickle

KNN_NEIGHBORS = 5
RANDOM_STATE = 42
CV_FOLDS = 5
SCORING = "f1_macro"
SEARCH_SAMPLE_SIZE = 8000
PARAMETER_GRIDS = {
    "dummy": {},
    "knn": {
        "kneighborsclassifier__n_neighbors": list(range(1,20)),
        "kneighborsclassifier__weights": ["uniform", "distance"],
    },
    "svm": {"svc__C": [1, 10], "svc__gamma": ["scale", 0.001]},
    "mlp_features": {"mlpclassifier__alpha": [1e-4, 1e-2], "mlpclassifier__max_iter": [20, 50]},
}
# The MLP on the features has the size and learning rate of the MLP on the pixels (networks.py), so the
# two differ only in what they read. Its epoch count is searched instead of stopped early: sklearn's early
# stopping holds out a stratified part, which fails on the classes with a single image.
FEATURE_MLP_HIDDEN_UNITS = (1024, 512)
FEATURE_MLP_LEARNING_RATE = 3e-4
FEATURE_MLP_BATCH_SIZE = 256

def search_hyperparameters(model_name: str, saved_name: str, estimator, training: TrainingRows, target: str) -> dict:
    """Cross-validate every combination of PARAMETER_GRIDS[model_name] on a random sample of train's products
    (the whole train would take hours for the SVM) and return the best one. The folds are grouped by
    product, so an augmented copy always falls in the same fold as its original: otherwise KNN would
    find the copy as the nearest neighbour of its original, and the score would be inflated."""
    products = np.unique(training.product_ids)
    sampled_products = np.random.default_rng(RANDOM_STATE).choice(products, size=min(SEARCH_SAMPLE_SIZE, len(products)), replace=False)
    sample = np.isin(training.product_ids, sampled_products)
    folds = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(estimator, PARAMETER_GRIDS[model_name], scoring=SCORING, cv=folds, return_train_score=True)
    search.fit(training.features[sample], training.labels[sample], groups=training.product_ids[sample])
    save_search_table(search, saved_name, target)
    print(f"{target}: best {search.best_params_} (cross-validated {SCORING} {search.best_score_:.3f})")
    return search.best_params_

def save_search_table(search: GridSearchCV, saved_name: str, target: str) -> None:
    """One row per parameter combination: mean train and cross-validation score, spread between folds and fit time."""
    columns = ["params", "mean_train_score", "mean_test_score", "std_test_score", "mean_fit_time"]
    table = pd.DataFrame(search.cv_results_)[columns].sort_values("mean_test_score", ascending=False)
    results_dir = Path(saved_name) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / f"cv_search_{target}.csv", index=False)

@dataclass
class TrainingRows:
    """The feature rows one target is trained on, with the product each row comes from."""
    features: np.ndarray
    labels: np.ndarray
    product_ids: np.ndarray

def train_model(model_name: str, augmented: bool) -> None:
    """Train models/<model_name>.pkl, or models/<model_name>_augmented.pkl when train also gets the rows of its augmented copies."""
    saved_name = f"{model_name}_augmented" if augmented else model_name
    bundle = {"model_type": model_name, "augmented": augmented, "targets": TARGET_COLUMNS, "feature_dimension": {}, "estimators": {}, "best_parameters": {}}
    if model_name == "kmeans":
        bundle["cluster_to_label"] = {}

    for target in TARGET_COLUMNS:
        training = training_rows(target, augmented)
        bundle["feature_dimension"][target] = training.features.shape[1]
        estimator = build_estimator(model_name, class_count=len(np.unique(training.labels)))
        # Basicamente hacemos k-fold para los modelos que necesitamos buscar hyperparametros
        if model_name in PARAMETER_GRIDS:
            best_parameters = search_hyperparameters(model_name, saved_name, estimator, training, target)
            estimator.set_params(**best_parameters)
            bundle["best_parameters"][target] = best_parameters
        estimator.fit(training.features, training.labels)
        bundle["estimators"][target] = estimator
        if model_name == "kmeans":
            bundle["cluster_to_label"][target] = majority_label_per_cluster(estimator.labels_, training.labels)

    bundle["validation_macro_f1"] = validation_macro_f1(bundle)
    path = save_pickle(bundle, MODELS_DIR / f"{saved_name}.pkl")
    print(f"Validation macro F1: {bundle['validation_macro_f1']}")
    print(f"Saved {saved_name} to {path}")

def training_rows(target: str, augmented: bool) -> TrainingRows:
    """Train's feature rows for one target; when augmented, followed by the rows of its augmented copies."""
    archives = [load_archive(features_path("train", target))]
    if augmented:
        archives.append(load_archive(features_path("train_augmented", target)))
    return TrainingRows(
        features=np.concatenate([features_for(archive) for archive in archives]),
        labels=np.concatenate([labels_for(archive, target) for archive in archives]),
        product_ids=np.concatenate([archive["id"] for archive in archives]),
    )

def build_estimator(model_name: str, class_count: int):
    """Return an untrained estimator. KMeans gets one cluster per class."""
    if model_name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if model_name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS))
    if model_name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))
    if model_name == "mlp_features":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=FEATURE_MLP_HIDDEN_UNITS, learning_rate_init=FEATURE_MLP_LEARNING_RATE,
                                                             batch_size=FEATURE_MLP_BATCH_SIZE, random_state=RANDOM_STATE))
    return KMeans(n_clusters=class_count, n_init=10, random_state=RANDOM_STATE)

def majority_label_per_cluster(cluster_ids: np.ndarray, labels: np.ndarray) -> dict[int, str]:
    """KMeans does not know the labels, so each cluster is named after the most common label inside it."""
    cluster_to_label = {}
    for cluster_id in np.unique(cluster_ids):
        values, counts = np.unique(labels[cluster_ids == cluster_id], return_counts=True)
        cluster_to_label[int(cluster_id)] = str(values[np.argmax(counts)])
    return cluster_to_label

def validation_macro_f1(bundle: dict) -> dict[str, float]:
    scores = {}
    for target in TARGET_COLUMNS:
        validation_data = load_archive(features_path("validation", target))
        y_predicted = predict_target(bundle, target, features_for(validation_data))
        scores[target] = float(f1_score(labels_for(validation_data, target), y_predicted, average="macro", zero_division=0))
    return scores

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one estimator per target and save it to models/<model>.pkl.")
    parser.add_argument("model", choices=MODEL_NAMES)
    parser.add_argument("--augmented", action="store_true", help=f"also train on the augmented copies of train (only {', '.join(AUGMENTED_MODELS)})")
    arguments = parser.parse_args()
    if arguments.augmented and arguments.model not in AUGMENTED_MODELS:
        parser.error(f"--augmented is only for {', '.join(AUGMENTED_MODELS)}, not {arguments.model}")
    train_model(arguments.model, arguments.augmented)