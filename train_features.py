"""Train a model on the ResNet18 features: one estimator per target, saved to models/<model>.pkl.

Usage: python -m train_features knn
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common import MODEL_NAMES, MODELS_DIR, TARGET_COLUMNS, features_for, labels_for, load_archive, predict_target, save_pickle

TRAIN_FEATURES = Path("features/train.npz")
VALIDATION_FEATURES = Path("features/validation.npz")
KNN_NEIGHBORS = 5
RANDOM_STATE = 42

def train_model(model_name: str) -> None:
    train_data = load_archive(TRAIN_FEATURES)
    x_train = features_for(train_data)
    bundle = {"model_type": model_name, "targets": TARGET_COLUMNS, "feature_dimension": x_train.shape[1], "estimators": {}}
    if model_name == "kmeans":
        bundle["cluster_to_label"] = {}

    for target in TARGET_COLUMNS:
        y_train = labels_for(train_data, target)
        estimator = build_estimator(model_name, class_count=len(np.unique(y_train)))
        estimator.fit(x_train, y_train)
        bundle["estimators"][target] = estimator
        if model_name == "kmeans":
            bundle["cluster_to_label"][target] = majority_label_per_cluster(estimator.labels_, y_train)

    bundle["validation_accuracy"] = validation_accuracy(bundle)
    path = save_pickle(bundle, MODELS_DIR / f"{model_name}.pkl")
    print(f"Validation accuracy: {bundle['validation_accuracy']}")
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

def validation_accuracy(bundle: dict) -> dict[str, float]:
    validation_data = load_archive(VALIDATION_FEATURES)
    x_validation = features_for(validation_data)
    return {
        target: float(accuracy_score(labels_for(validation_data, target), predict_target(bundle, target, x_validation)))
        for target in TARGET_COLUMNS
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one estimator per target and save it to models/<model>.pkl.")
    parser.add_argument("model", choices=MODEL_NAMES)
    train_model(parser.parse_args().model)