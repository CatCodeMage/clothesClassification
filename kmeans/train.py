"""Train target-specific KMeans clusterers and map clusters to class labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score

try:
    from kmeans.common import TARGET_COLUMNS, features_for, labels_for, load_archive, save_pickle
except ModuleNotFoundError:  # pragma: no cover
    from common import TARGET_COLUMNS, features_for, labels_for, load_archive, save_pickle

DEFAULT_TRAIN_FEATURES = Path("features/train.npz")
DEFAULT_VALIDATION_FEATURES = Path("features/validation.npz")
DEFAULT_MODEL = Path("models/kmeans.pkl")
RANDOM_STATE = 42


def _cluster_label_map(cluster_ids: np.ndarray, labels: np.ndarray, fallback: str) -> dict[int, str]:
    mapping = {}
    for cluster_id in np.unique(cluster_ids):
        values, counts = np.unique(labels[cluster_ids == cluster_id], return_counts=True)
        mapping[int(cluster_id)] = str(values[np.argmax(counts)])
    return mapping


def train_model(
    train_features: str | Path = DEFAULT_TRAIN_FEATURES,
    validation_features: str | Path = DEFAULT_VALIDATION_FEATURES,
    model_path: str | Path = DEFAULT_MODEL,
) -> Path:
    train_data = load_archive(train_features)
    validation_data = load_archive(validation_features)
    x_train = features_for(train_data)
    x_validation = features_for(validation_data)
    if x_train.shape[1] != x_validation.shape[1]:
        raise ValueError("Train and validation feature dimensions do not match")
    if not len(x_train):
        raise ValueError("Training archive contains no samples")

    estimators = {}
    cluster_to_label = {}
    validation_scores = {}
    for target in TARGET_COLUMNS:
        y_train = labels_for(train_data, target)
        y_validation = labels_for(validation_data, target)
        if len(x_train) != len(y_train) or len(x_validation) != len(y_validation):
            raise ValueError(f"Feature/label length mismatch for {target}")
        classes = np.unique(y_train)
        estimator = KMeans(n_clusters=len(classes), random_state=RANDOM_STATE, n_init=10)
        estimator.fit(x_train)
        mapping = _cluster_label_map(estimator.labels_, y_train, str(classes[0]))
        cluster_to_label[target] = mapping
        estimators[target] = estimator
        validation_clusters = estimator.predict(x_validation)
        validation_pred = np.array([mapping.get(int(cluster), str(classes[0])) for cluster in validation_clusters])
        validation_scores[target] = float(accuracy_score(y_validation, validation_pred))

    bundle = {
        "model_type": "kmeans",
        "targets": TARGET_COLUMNS,
        "feature_dimension": int(x_train.shape[1]),
        "validation_accuracy": validation_scores,
        "estimators": estimators,
        "cluster_to_label": cluster_to_label,
    }
    output = save_pickle(bundle, model_path)
    scores = ", ".join(f"{target}={score:.3f}" for target, score in validation_scores.items())
    print(f"Validation accuracy: {scores}")
    print(f"Saved KMeans model for {', '.join(TARGET_COLUMNS)} to {output}")
    return output


if __name__ == "__main__":
    train_model()
