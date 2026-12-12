"""Train a model on the feature archives: one estimator per target, saved to models/<model>.pkl.

Usage: python -m train_features knn
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import MODEL_NAMES, MODELS_DIR, TARGET_COLUMNS, features_for, labels_for, load_archive, predict_target, save_pickle, features_path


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
}

def search_hyperparameters(model_name: str, estimator, x_train: np.ndarray, y_train: np.ndarray, target: str) -> dict:
    """Cross-validate every combination of PARAMETER_GRIDS[model_name] on a random sample of train
    (the whole train would take hours for the SVM) and return the best one."""
    sample = np.random.default_rng(RANDOM_STATE).choice(len(x_train), size=min(SEARCH_SAMPLE_SIZE, len(x_train)), replace=False)
    folds = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(estimator, PARAMETER_GRIDS[model_name], scoring=SCORING, cv=folds, return_train_score=True)
    search.fit(x_train[sample], y_train[sample])
    save_search_table(search, model_name, target)
    print(f"{target}: best {search.best_params_} (cross-validated {SCORING} {search.best_score_:.3f})")
    return search.best_params_

def save_search_table(search: GridSearchCV, model_name: str, target: str) -> None:
    """One row per parameter combination: mean train and cross-validation score, spread between folds and fit time."""
    columns = ["params", "mean_train_score", "mean_test_score", "std_test_score", "mean_fit_time"]
    table = pd.DataFrame(search.cv_results_)[columns].sort_values("mean_test_score", ascending=False)
    results_dir = Path(model_name) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / f"cv_search_{target}.csv", index=False)

def train_model(model_name: str) -> None:
    bundle = {"model_type": model_name, "targets": TARGET_COLUMNS, "feature_dimension": {}, "estimators": {}, "best_parameters": {}}
    if model_name == "kmeans":
        bundle["cluster_to_label"] = {}

    for target in TARGET_COLUMNS:
        train_data = load_archive(features_path("train", target))
        x_train = features_for(train_data)
        y_train = labels_for(train_data, target)
        bundle["feature_dimension"][target] = x_train.shape[1]
        estimator = build_estimator(model_name, class_count=len(np.unique(y_train)))
        # Basicamente hacemos k-fold para los modelos que necesitamos buscar hyperparametros
        if model_name in PARAMETER_GRIDS:
            best_parameters = search_hyperparameters(model_name, estimator, x_train, y_train, target)
            estimator.set_params(**best_parameters)
            bundle["best_parameters"][target] = best_parameters
        estimator.fit(x_train, y_train)
        bundle["estimators"][target] = estimator
        if model_name == "kmeans":
            bundle["cluster_to_label"][target] = majority_label_per_cluster(estimator.labels_, y_train)

    bundle["validation_macro_f1"] = validation_macro_f1(bundle)
    path = save_pickle(bundle, MODELS_DIR / f"{model_name}.pkl")
    print(f"Validation macro F1: {bundle['validation_macro_f1']}")    
    print(f"Saved {model_name} to {path}")

def build_estimator(model_name: str, class_count: int):
    """Return an untrained estimator. KMeans gets one cluster per class."""
    if model_name == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if model_name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS))
    if model_name == "svm":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE))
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
    train_model(parser.parse_args().model)