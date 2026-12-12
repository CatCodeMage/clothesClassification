"""Compare colour features for baseColour: the same KNN is trained on train with each kind of
feature and scored on validation. Grayscale images are left out, as for every baseColour model.

Usage: python -m experiments.compare_colour_features
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from colour_features import colour_histogram
from common import features_for, load_archive

DATASET_DIR = Path("dataset")
RESNET_FEATURES = {"train": Path("features/train.npz"), "validate": Path("features/validation.npz")}
RESULTS_FILE = Path("experiments/compare_colour_features.csv")
KNN_NEIGHBORS = 15
HISTOGRAM_VARIANTS = {
    "RGB 8x8x8, with background": ("RGB", (8, 8, 8), "keep"),
    "RGB 4x4x4, white background removed": ("RGB", (4, 4, 4), "white"),
    "RGB 8x8x8, white background removed": ("RGB", (8, 8, 8), "white"),
    "RGB 8x8x8, border background removed": ("RGB", (8, 8, 8), "border"),
    "HSV 12x4x4, white background removed": ("HSV", (12, 4, 4), "white"),
    "HSV 18x6x6, white background removed": ("HSV", (18, 6, 6), "white"),
    "HSV 18x6x6, border background removed": ("HSV", (18, 6, 6), "border"),
}

def load_colour_split(split: str) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Ids, pixels and colour labels of the RGB images of a split that have a baseColour."""
    styles = pd.read_csv(DATASET_DIR / split / "styles.csv", usecols=["id", "baseColour"]).dropna()
    ids, images, labels = [], [], []
    for product in styles.itertuples():
        with Image.open(DATASET_DIR / split / "images" / f"{product.id}.jpg") as image:
            if image.mode != "RGB":
                continue
            ids.append(product.id)
            images.append(np.asarray(image))
            labels.append(product.baseColour)
    return np.array(ids), images, np.array(labels)


def resnet_features_for(split: str, ids: np.ndarray) -> np.ndarray:
    """The ResNet18 features of the given products, in the same order as ids."""
    archive = load_archive(RESNET_FEATURES[split])
    row_of_id = {int(product_id): row for row, product_id in enumerate(archive["id"])}
    return features_for(archive)[[row_of_id[int(product_id)] for product_id in ids]]


def knn_scores(x_train: np.ndarray, y_train: np.ndarray, x_validation: np.ndarray, y_validation: np.ndarray) -> dict:
    model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=KNN_NEIGHBORS, weights="distance"))
    predicted = model.fit(x_train, y_train).predict(x_validation)
    return {
        "dimensions": x_train.shape[1],
        "macro F1": f1_score(y_validation, predicted, average="macro", zero_division=0),
        "accuracy": accuracy_score(y_validation, predicted),
    }


def histograms(images: list[np.ndarray], variant: tuple) -> np.ndarray:
    return np.array([colour_histogram(image, *variant) for image in images])


if __name__ == "__main__":
    train_ids, train_images, y_train = load_colour_split("train")
    validation_ids, validation_images, y_validation = load_colour_split("validate")
    resnet_train = resnet_features_for("train", train_ids)
    resnet_validation = resnet_features_for("validate", validation_ids)

    rows = {"ResNet18 features": knn_scores(resnet_train, y_train, resnet_validation, y_validation)}
    for name, variant in HISTOGRAM_VARIANTS.items():
        histogram_train = histograms(train_images, variant)
        histogram_validation = histograms(validation_images, variant)
        rows[name] = knn_scores(histogram_train, y_train, histogram_validation, y_validation)
        rows[f"ResNet18 + {name}"] = knn_scores(
            np.hstack([resnet_train, histogram_train]), y_train, np.hstack([resnet_validation, histogram_validation]), y_validation
        )
        print(f"done: {name}", flush=True)

    table = pd.DataFrame.from_dict(rows, orient="index").sort_values("macro F1", ascending=False)
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    table.to_csv(RESULTS_FILE, index_label="features")
    print(table.round(3).to_string())