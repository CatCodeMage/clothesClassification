"""Evaluate a trained model on test: metrics.json, confusion matrices and ROC curves.
Feature models (knn, svm...) read the test feature archives; networks (mlp...) read the test images.

Usage: python -m evaluation knn
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from common import MODEL_NAMES, TARGET_COLUMNS, features_for, features_path, jsonable, labels_for, load_archive, load_model, predict_target
from image_data import NO_LABEL, encode_labels, load_image_split
from networks import NETWORK_BUILDERS, available_device, load_network, predict_probabilities

ROC_CLASSES_DRAWN = 10
ROC_FIGURE_SIZE = (11, 6)

@dataclass
class TargetPredictions:
    """What a model says about one target on test, next to the truth."""
    y_true: np.ndarray
    y_pred: np.ndarray
    classes: list[str]
    probabilities: np.ndarray | None

def evaluate_model(model_name: str) -> dict:
    """Evaluate models/<model_name> on test and save everything in <model_name>/results."""
    results_dir = Path(model_name) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"model": model_name, "targets": {}}
    for target, predictions in test_predictions(model_name).items():
        metrics["targets"][target] = evaluate_target(
            predictions.y_true, predictions.y_pred, predictions.classes, predictions.probabilities, target, results_dir
        )
    (results_dir / "metrics.json").write_text(json.dumps(jsonable(metrics), indent=2), encoding="utf-8")
    print(f"Saved metrics and plots to {results_dir}")
    return metrics

def test_predictions(model_name: str) -> dict[str, TargetPredictions]:
    if model_name in NETWORK_BUILDERS:
        return network_test_predictions(model_name)
    return feature_model_test_predictions(model_name)

def feature_model_test_predictions(model_name: str) -> dict[str, TargetPredictions]:
    """Each target is predicted from its own test feature archive."""
    bundle = load_model(model_name)
    predictions = {}
    for target in TARGET_COLUMNS:
        data = load_archive(features_path("test", target))
        x_test = features_for(data)
        y_true = labels_for(data, target)
        classes, probabilities = classes_and_probabilities(bundle, target, x_test, y_true)
        predictions[target] = TargetPredictions(y_true, predict_target(bundle, target, x_test), classes, probabilities)
    return predictions

def network_test_predictions(model_name: str) -> dict[str, TargetPredictions]:
    """One pass of the network over the test images gives the three targets. Images without a label
    for a target (grayscale ones for baseColour) are left out of that target, as in training."""
    device = available_device()
    network, class_names = load_network(model_name, device)
    test = load_image_split("test")
    probabilities = predict_probabilities(network, torch.from_numpy(test.pixels).to(device))
    encoded_labels = encode_labels(test, class_names)
    predictions = {}
    for target in TARGET_COLUMNS:
        has_label = encoded_labels[target] != NO_LABEL
        classes = class_names[target]
        target_probabilities = probabilities[target][has_label]
        y_true = test.labels[target].to_numpy()[has_label].astype(str)
        y_pred = np.array(classes)[target_probabilities.argmax(axis=1)]
        predictions[target] = TargetPredictions(y_true, y_pred, classes, target_probabilities)
    return predictions

def classes_and_probabilities(bundle: dict, target: str, features, y_true) -> tuple[list[str], np.ndarray | None]:
    """Return the class order and its probabilities. KMeans has no probabilities, so its classes are
    the labels of its clusters plus any test label that no cluster maps to."""
    if "cluster_to_label" in bundle:
        cluster_labels = set(bundle["cluster_to_label"][target].values())
        return sorted(cluster_labels | set(y_true)), None
    estimator = bundle["estimators"][target]
    return [str(label) for label in estimator.classes_], estimator.predict_proba(features)

def evaluate_target(y_true, y_pred, classes: list[str], probabilities, target: str, output_dir: Path) -> dict:
    """Compute the metrics of one target and save its confusion matrix and ROC plot."""
    save_confusion_matrix(y_true, y_pred, classes, target, output_dir)
    auc_values = save_roc(y_true, probabilities, classes, target, output_dir)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "classification_report": classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0),
        "classes": classes,
        "roc_auc": auc_values,
    }

def save_confusion_matrix(y_true, y_pred, classes: list[str], target: str, output_dir: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=classes)
    class_count = len(classes)
    figure_side = max(4.5, min(14, 3.5 + class_count * 0.075))
    label_size = max(4, min(9, 180 / max(class_count, 1)))
    figure, axis = plt.subplots(figsize=(figure_side, figure_side))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(title=f"Confusion matrix: {target}", xlabel="Predicted label", ylabel="True label")
    positions = np.arange(class_count)
    axis.set_xticks(positions, classes, rotation=90, fontsize=label_size)
    axis.set_yticks(positions, classes, fontsize=label_size)
    save_figure(figure, output_dir / f"confusion_matrix_{target}.png")

def save_roc(y_true, probabilities, classes: list[str], target: str, output_dir: Path) -> dict | None:
    """Save a one-vs-rest ROC plot and return the AUC of every class, or None if there is no ROC."""
    if probabilities is None:
        save_roc_message("ROC unavailable: the model has no class probabilities", target, output_dir)
        return None
    curves, auc_values = one_vs_rest_curves(y_true, probabilities, classes)
    if not curves:
        save_roc_message("ROC unavailable: test set has one class", target, output_dir)
        return None

    most_frequent = sorted(curves, key=lambda label: np.sum(y_true == label), reverse=True)[:ROC_CLASSES_DRAWN]
    figure, axis = plt.subplots(figsize=ROC_FIGURE_SIZE)
    for label in most_frequent:
        false_positive, true_positive = curves[label]
        axis.plot(false_positive, true_positive, label=f"{label} (AUC={auc_values[label]:.3f})")
    axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(
        title=f"ROC curve: {target} ({len(most_frequent)} most frequent of {len(curves)} classes)",
        xlabel="False positive rate",
        ylabel="True positive rate",
    )
    axis.legend(fontsize="small", loc="upper left", bbox_to_anchor=(1.02, 1))
    save_figure(figure, output_dir / f"roc_{target}.png")
    return auc_values

def one_vs_rest_curves(y_true, probabilities, classes: list[str]) -> tuple[dict, dict]:
    """Return the ROC curve and the AUC of every class that appears in the test set."""
    curves = {}
    auc_values = {}
    for index, label in enumerate(classes):
        truth = (y_true == label).astype(int)
        if truth.min() == truth.max():
            continue
        false_positive, true_positive, _ = roc_curve(truth, probabilities[:, index])
        curves[label] = (false_positive, true_positive)
        auc_values[label] = roc_auc_score(truth, probabilities[:, index])
    return curves, auc_values

def save_roc_message(message: str, target: str, output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=ROC_FIGURE_SIZE)
    axis.text(0.5, 0.5, message, ha="center", va="center")
    axis.set_axis_off()
    save_figure(figure, output_dir / f"roc_{target}.png")

def save_figure(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained model on test.")
    parser.add_argument("model", choices=MODEL_NAMES + tuple(NETWORK_BUILDERS))
    evaluate_model(parser.parse_args().model)