"""Evaluate a trained model on test: metrics.json, confusion matrices, ROC and precision-recall curves.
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
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from common import AUGMENTED_MODEL_NAMES, MODEL_NAMES, TARGET_COLUMNS, features_for, features_path, jsonable, labels_for, load_archive, load_model, predict_target
from image_data import NO_LABEL, encode_labels, load_image_split
from networks import NETWORK_MODEL_NAMES, PER_TARGET_NETWORK, available_device, combine_per_target, load_network, predict_probabilities

CURVE_CLASSES_DRAWN = 10
CURVE_FIGURE_SIZE = (11, 6)

@dataclass(frozen=True)
class CurveKind:
    """A one-vs-rest curve: its file prefix, its axes and the number that sums it up."""
    file_prefix: str
    title: str
    x_label: str
    y_label: str
    summary_name: str

ROC = CurveKind("roc", "ROC curve", "False positive rate", "True positive rate", "AUC")
PRECISION_RECALL = CurveKind("pr", "Precision-recall curve", "Recall", "Precision", "AP")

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
    if model_name in NETWORK_MODEL_NAMES:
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
    if model_name == PER_TARGET_NETWORK:
        return combine_per_target(model_name, single_network_test_predictions)
    return single_network_test_predictions(model_name)

def single_network_test_predictions(model_name: str) -> dict[str, TargetPredictions]:
    """One pass of the network over the test images gives every target it has a head for. Images without
    a label for a target (grayscale ones for baseColour) are left out of that target, as in training."""
    device = available_device()
    network, class_names = load_network(model_name, device)
    test = load_image_split("test")
    probabilities = predict_probabilities(network, torch.from_numpy(test.pixels).to(device))
    encoded_labels = encode_labels(test, class_names)
    predictions = {}
    for target in network.targets:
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
    """Compute the metrics of one target and save its confusion matrix, ROC and precision-recall plots.
    Macro F1, the metric models are chosen by, counts the classes that appear in the test truth or in
    the predictions, as in training: a class the model can predict but test never shows is not a 0."""
    save_confusion_matrix(y_true, y_pred, classes, target, output_dir)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "classification_report": classification_report(y_true, y_pred, output_dict=True, zero_division=0),
        "classes": classes,
        "roc_auc": save_curves(ROC, y_true, probabilities, classes, target, output_dir),
        "average_precision": save_curves(PRECISION_RECALL, y_true, probabilities, classes, target, output_dir),
    }

def save_confusion_matrix(y_true, y_pred, classes: list[str], target: str, output_dir: Path) -> None:
    """Each row is divided by its class's test images, so the diagonal is every class's recall and a
    small class weighs as much as a big one, as in macro F1. Raw counts would only show the big classes."""
    matrix = confusion_matrix(y_true, y_pred, labels=classes, normalize="true")
    class_count = len(classes)
    figure_side = max(4.5, min(14, 3.5 + class_count * 0.075))
    label_size = max(4, min(9, 180 / max(class_count, 1)))
    figure, axis = plt.subplots(figsize=(figure_side, figure_side))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    figure.colorbar(image, ax=axis, label="Share of the true class")
    axis.set(title=f"Confusion matrix: {target}\nshare of each true class (diagonal = recall)", xlabel="Predicted label", ylabel="True label")
    positions = np.arange(class_count)
    axis.set_xticks(positions, classes, rotation=90, fontsize=label_size)
    axis.set_yticks(positions, classes, fontsize=label_size)
    save_figure(figure, output_dir / f"confusion_matrix_{target}.png")

def save_curves(kind: CurveKind, y_true, probabilities, classes: list[str], target: str, output_dir: Path) -> dict | None:
    """Save a one-vs-rest plot of the CURVE_CLASSES_DRAWN most frequent test classes and return the
    summary number (AUC or AP) of every class, or None if there are no curves."""
    if probabilities is None:
        save_curve_message(kind, "the model has no class probabilities", target, output_dir)
        return None
    curves, summaries = one_vs_rest_curves(kind, y_true, probabilities, classes)
    if not curves:
        save_curve_message(kind, "test set has one class", target, output_dir)
        return None
    most_frequent = sorted(curves, key=lambda label: np.sum(y_true == label), reverse=True)[:CURVE_CLASSES_DRAWN]
    figure, axis = plt.subplots(figsize=CURVE_FIGURE_SIZE)
    for label in most_frequent:
        x_values, y_values = curves[label]
        axis.plot(x_values, y_values, label=f"{label} ({kind.summary_name}={summaries[label]:.3f})")
    if kind is ROC:
        axis.plot([0, 1], [0, 1], "k--", linewidth=1)
    axis.set(
        title=f"{kind.title}: {target} ({len(most_frequent)} most frequent of {len(curves)} classes)",
        xlabel=kind.x_label,
        ylabel=kind.y_label,
    )
    axis.legend(fontsize="small", loc="upper left", bbox_to_anchor=(1.02, 1))
    save_figure(figure, output_dir / f"{kind.file_prefix}_{target}.png")
    return summaries

def one_vs_rest_curves(kind: CurveKind, y_true, probabilities, classes: list[str]) -> tuple[dict, dict]:
    """Return the curve and its summary number for every class that appears in the test set."""
    curves = {}
    summaries = {}
    for index, label in enumerate(classes):
        truth = (y_true == label).astype(int)
        if truth.min() == truth.max():
            continue
        curves[label], summaries[label] = one_class_curve(kind, truth, probabilities[:, index])
    return curves, summaries

def one_class_curve(kind: CurveKind, truth: np.ndarray, scores: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray], float]:
    """The (x, y) points of one class's curve and its summary: AUC for ROC, average precision for PR."""
    if kind is ROC:
        false_positive, true_positive, _ = roc_curve(truth, scores)
        return (false_positive, true_positive), roc_auc_score(truth, scores)
    precision, recall, _ = precision_recall_curve(truth, scores)
    return (recall, precision), average_precision_score(truth, scores)

def save_curve_message(kind: CurveKind, reason: str, target: str, output_dir: Path) -> None:
    figure, axis = plt.subplots(figsize=CURVE_FIGURE_SIZE)
    axis.text(0.5, 0.5, f"{kind.title} unavailable: {reason}", ha="center", va="center")
    axis.set_axis_off()
    save_figure(figure, output_dir / f"{kind.file_prefix}_{target}.png")

def save_figure(figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a trained model on test.")
    parser.add_argument("model", choices=MODEL_NAMES + AUGMENTED_MODEL_NAMES + NETWORK_MODEL_NAMES)
    evaluate_model(parser.parse_args().model)