"""Do the classes with few training images fail because they have few images? Every trained model given
is scored on validation class by class, and each class's F1 is set against how many train images it has.
Two views: one point per class (train images against F1), and the macro F1 of only the classes with at
least N train images, for growing N. Nothing is trained and nothing is chosen with these scores.

Usage: python -m experiments.data_amount.class_size knn mlp
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

from common import AUGMENTED_MODEL_NAMES, MODEL_NAMES, TARGET_COLUMNS, features_for, features_path, labels_for, load_archive, load_model, predict_target
from image_data import load_image_split
from networks import NETWORK_MODEL_NAMES, PER_TARGET_NETWORK, available_device, combine_per_target, load_network, predict_classes

RESULTS_DIR = Path("experiments/data_amount")
DEFAULT_MODELS = ("knn", "mlp")
MINIMUM_TRAIN_IMAGES = (0, 10, 25, 50, 100, 200, 500, 1000)
MODEL_COLORS = ("#2a6f97", "#e07a1f", "#4d9a5b", "#8a5cb8", "#c2484d", "#8c6d31", "#5f9ea0")

def train_class_counts(target: str) -> Counter:
    """Train images per class, counted on the archive the target is trained on (baseColour's leaves out
    the grayscale images, which the networks do not learn colour from either)."""
    return Counter(labels_for(load_archive(features_path("train", target)), target))

def per_class_scores(true_labels: np.ndarray, predicted_labels: np.ndarray, train_counts: Counter) -> pd.DataFrame:
    """One row per class: its train and validation images and its F1. The classes are those in either the
    true or the predicted labels, as in the project's macro F1, so the mean of the f1 column is that score."""
    classes = sorted(set(true_labels) | set(predicted_labels))
    scores = f1_score(true_labels, predicted_labels, labels=classes, average=None, zero_division=0)
    validation_counts = Counter(true_labels)
    return pd.DataFrame({
        "class": classes,
        "train_images": [train_counts[name] for name in classes],
        "validation_images": [validation_counts[name] for name in classes],
        "f1": scores,
    })

def validation_predictions(model_name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The true and the predicted class names of every validation image, per target."""
    if model_name in NETWORK_MODEL_NAMES:
        return network_validation_predictions(model_name)
    return feature_model_validation_predictions(model_name)

def feature_model_validation_predictions(model_name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    bundle = load_model(model_name)
    predictions = {}
    for target in TARGET_COLUMNS:
        validation = load_archive(features_path("validation", target))
        predictions[target] = (labels_for(validation, target), predict_target(bundle, target, features_for(validation)))
    return predictions

def network_validation_predictions(model_name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if model_name == PER_TARGET_NETWORK:
        return combine_per_target(model_name, single_network_validation_predictions)
    return single_network_validation_predictions(model_name)

def single_network_validation_predictions(model_name: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The grayscale images are left out of baseColour, as when the networks are scored."""
    device = available_device()
    network, class_names = load_network(model_name, device)
    validation = load_image_split("validation")
    predicted_positions = predict_classes(network, torch.from_numpy(validation.pixels).to(device))
    predictions = {}
    for target in network.targets:
        has_label = ~validation.is_grayscale if target == "baseColour" else np.ones(len(validation.ids), dtype=bool)
        true_labels = validation.labels[target].to_numpy().astype(str)[has_label]
        predicted_labels = np.array(class_names[target])[predicted_positions[target]][has_label]
        predictions[target] = (true_labels, predicted_labels)
    return predictions

def macro_f1_from_minimum_size(class_scores: pd.DataFrame) -> pd.DataFrame:
    """For each N of MINIMUM_TRAIN_IMAGES, the macro F1 of only the classes with at least N train images."""
    rows = []
    for minimum in MINIMUM_TRAIN_IMAGES:
        kept = class_scores[class_scores["train_images"] >= minimum]
        if len(kept):
            rows.append({"minimum_train_images": minimum, "classes": len(kept), "macro_f1": kept["f1"].mean()})
    return pd.DataFrame(rows)

def save_class_size_plot(class_scores: pd.DataFrame, thresholds: pd.DataFrame, path: Path) -> None:
    """Top row: one point per class and model. Bottom row: macro F1 of the classes kept for each minimum."""
    figure, axes = plt.subplots(2, len(TARGET_COLUMNS), figsize=(16, 9))
    model_colors = dict(zip(class_scores["model"].unique(), MODEL_COLORS))
    for column, target in enumerate(TARGET_COLUMNS):
        points_axes, curve_axes = axes[0, column], axes[1, column]
        for model_name, color in model_colors.items():
            scores = class_scores[(class_scores["model"] == model_name) & (class_scores["target"] == target)]
            # A class seen only in validation has 0 train images, which a logarithmic axis cannot show: it sits at 1.
            points_axes.scatter(scores["train_images"].clip(lower=1), scores["f1"], s=18, alpha=0.6, color=color, label=model_name)
            curve = thresholds[(thresholds["model"] == model_name) & (thresholds["target"] == target)]
            curve_axes.plot(curve["minimum_train_images"].clip(lower=1), curve["macro_f1"], marker="o", color=color, label=model_name)
        points_axes.set(xscale="log", xlabel="Train images of the class (log scale)", ylabel="Validation F1 of the class", title=target, ylim=(-0.03, 1.03))
        curve_axes.set(xscale="log", xlabel="Minimum train images of the classes kept (log scale)", ylabel="Validation macro F1 of the kept classes", ylim=(0, 1))
        for each_axes in (points_axes, curve_axes):
            each_axes.grid(alpha=0.3)
            each_axes.set_axisbelow(True)
            each_axes.legend(loc="lower right")
    figure.suptitle("Classes with few train images score lower: F1 of each class against its train images")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)

def compare_class_sizes(model_names: tuple[str, ...]) -> None:
    counts_per_target = {target: train_class_counts(target) for target in TARGET_COLUMNS}
    class_tables, threshold_tables = [], []
    for model_name in model_names:
        for target, (true_labels, predicted_labels) in validation_predictions(model_name).items():
            class_scores = per_class_scores(true_labels, predicted_labels, counts_per_target[target]).assign(model=model_name, target=target)
            class_tables.append(class_scores)
            threshold_tables.append(macro_f1_from_minimum_size(class_scores).assign(model=model_name, target=target))
            correlation = spearmanr(class_scores["train_images"], class_scores["f1"]).statistic
            print(f"{model_name} {target}: macro F1 {class_scores['f1'].mean():.3f}, Spearman correlation of train images and F1 {correlation:.2f}")
    class_scores, thresholds = pd.concat(class_tables), pd.concat(threshold_tables)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    class_scores.to_csv(RESULTS_DIR / "class_size.csv", index=False)
    thresholds.to_csv(RESULTS_DIR / "class_size_thresholds.csv", index=False)
    save_class_size_plot(class_scores, thresholds, RESULTS_DIR / "class_size.png")
    print(thresholds.pivot_table(index="minimum_train_images", columns=["target", "model"], values="macro_f1").round(3).to_string())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Set the validation F1 of every class against its number of train images.")
    parser.add_argument("models", nargs="*", default=DEFAULT_MODELS, choices=MODEL_NAMES + AUGMENTED_MODEL_NAMES + NETWORK_MODEL_NAMES)
    arguments = parser.parse_args()
    compare_class_sizes(tuple(arguments.models))
