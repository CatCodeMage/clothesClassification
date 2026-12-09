"""Evaluate a trained model on the test features: metrics.json, confusion matrices and ROC curves.

Usage: python -m evaluation knn
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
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

from common import MODEL_NAMES, TARGET_COLUMNS, features_for, jsonable, labels_for, load_archive, load_model, predict_target

TEST_FEATURES = Path("features/test.npz")
ROC_CLASSES_DRAWN = 10
ROC_FIGURE_SIZE = (11, 6)


def evaluate_model(model_name: str) -> dict:
    """Evaluate models/<model_name>.pkl and save everything in <model_name>/results."""
    data = load_archive(TEST_FEATURES)
    x_test = features_for(data)
    bundle = load_model(model_name, x_test.shape[1])
    results_dir = Path(model_name) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"model": bundle.get("model_type", model_name), "targets": {}}

    for target in TARGET_COLUMNS:
        y_true = labels_for(data, target)
        y_pred = predict_target(bundle, target, x_test)
        classes, probabilities = classes_and_probabilities(bundle, target, x_test, y_true)
        metrics["targets"][target] = evaluate_target(y_true, y_pred, classes, probabilities, target, results_dir)

    (results_dir / "metrics.json").write_text(json.dumps(jsonable(metrics), indent=2), encoding="utf-8")
    print(f"Saved metrics and plots to {results_dir}")
    return metrics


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
    parser = argparse.ArgumentParser(description="Evaluate a trained model on the test features.")
    parser.add_argument("model", choices=MODEL_NAMES)
    evaluate_model(parser.parse_args().model)