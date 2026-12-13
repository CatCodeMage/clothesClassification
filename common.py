"""Data loading, model loading and prediction shared by every model."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Mapping

import numpy as np

TARGET_COLUMNS = ("subCategory", "articleType", "baseColour")
TARGET_ALIASES = {"color": "baseColour", "type": "subCategory", "subtype": "articleType"}
MODEL_NAMES = ("dummy", "knn", "svm", "kmeans", "mlp_features")
# The feature models that can also train on augmented copies of train (see augmented_features.py); the
# SVM is left out because its training time grows with the square of the number of rows.
AUGMENTED_MODELS = ("knn", "kmeans")
AUGMENTED_MODEL_NAMES = tuple(f"{model_name}_augmented" for model_name in AUGMENTED_MODELS)
MODELS_DIR = Path("models")
FEATURES_DIR = Path("features")
DATASET_DIR = Path("dataset")
IMAGE_FOLDER_OF_SPLIT = {"train": "train", "validation": "validate", "test": "test"}

def features_path(split: str, target: str) -> Path:
    """The feature archive a target is trained and evaluated on. baseColour has its own (ResNet18 features
    plus a colour histogram, without the grayscale images); the other targets share the ResNet18 one."""
    prefix = "colour_" if target == "baseColour" else ""
    return FEATURES_DIR / f"{prefix}{split}.npz"

def load_archive(path: str | Path) -> dict[str, np.ndarray]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Feature archive not found: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def target_key(data: Mapping[str, np.ndarray], target: str) -> str:
    candidates = (f"target_{target}", target)
    candidates += tuple(alias for alias, canonical in TARGET_ALIASES.items() if canonical == target)
    for key in candidates:
        if key in data:
            return key
    raise KeyError(f"Target {target!r} is missing from archive; tried {candidates}")


def labels_for(data: Mapping[str, np.ndarray], target: str) -> np.ndarray:
    return np.asarray(data[target_key(data, target)]).reshape(-1).astype(str)


def features_for(data: Mapping[str, np.ndarray]) -> np.ndarray:
    if "features" not in data:
        raise KeyError("Feature archive must contain a 'features' array")
    features = np.asarray(data["features"])
    if features.ndim != 2:
        raise ValueError(f"Expected a 2-D feature matrix, got shape {features.shape}")
    return features.astype(np.float32, copy=False)


def save_pickle(value: object, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(value, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_pickle(path: str | Path) -> object:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def jsonable(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value

def load_model(model_name: str) -> dict:
    path = MODELS_DIR / f"{model_name}.pkl"
    bundle = load_pickle(path)
    if not isinstance(bundle, dict) or "estimators" not in bundle:
        raise ValueError(f"Unsupported model artifact: {path}")
    return bundle

def predict_target(bundle: dict, target: str, features: np.ndarray) -> np.ndarray:
    """Predict one target; KMeans predicts clusters, which are translated to their majority label."""
    expected = bundle["feature_dimension"][target]
    if features.shape[1] != expected:
        raise ValueError(f"The {target} model expects {expected} features, got {features.shape[1]}")
    estimator = bundle["estimators"][target]

    if "cluster_to_label" in bundle:
        cluster_to_label = bundle["cluster_to_label"][target]
        return np.array([str(cluster_to_label[int(cluster)]) for cluster in estimator.predict(features)])
    return estimator.predict(features).astype(str)