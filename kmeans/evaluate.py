"""Evaluate the KMeans bundle on test features and save metrics and plots."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

try:
    from kmeans.common import TARGET_COLUMNS, features_for, jsonable, labels_for, load_archive, load_pickle
except ModuleNotFoundError:  # pragma: no cover
    from common import TARGET_COLUMNS, features_for, jsonable, labels_for, load_archive, load_pickle

DEFAULT_TEST_FEATURES = Path("features/test.npz")
DEFAULT_MODEL = Path("models/kmeans.pkl")
DEFAULT_RESULTS = Path("kmeans/results")


def evaluate(test_features: str | Path = DEFAULT_TEST_FEATURES, model_path: str | Path = DEFAULT_MODEL, results_dir: str | Path = DEFAULT_RESULTS) -> dict:
    data = load_archive(test_features)
    bundle = load_pickle(model_path)
    if not isinstance(bundle, dict) or "estimators" not in bundle or "cluster_to_label" not in bundle:
        raise ValueError(f"Unsupported model artifact: {model_path}")
    x_test = features_for(data)
    expected = bundle.get("feature_dimension")
    if expected is not None and x_test.shape[1] != expected:
        raise ValueError(f"Expected {expected} features, got {x_test.shape[1]}")
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics = {"model": bundle.get("model_type", "unknown"), "targets": {}}
    for target in TARGET_COLUMNS:
        y_true = labels_for(data, target)
        estimator = bundle["estimators"][target]
        clusters = estimator.predict(x_test)
        mapping = bundle["cluster_to_label"][target]
        y_pred = np.array([str(mapping[int(cluster)]) for cluster in clusters])
        labels = sorted(set(mapping.values()) | set(y_true))
        target_metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
            "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "classification_report": classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0),
            "classes": labels,
            "roc_auc": None,
        }
        metrics["targets"][target] = target_metrics
        matrix = confusion_matrix(y_true, y_pred, labels=labels)
        figure, axis = plt.subplots(figsize=(max(4.5, min(14, 3.5 + len(labels) * 0.075)),) * 2)
        image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
        figure.colorbar(image, ax=axis)
        axis.set(title=f"Confusion matrix: {target}", xlabel="Predicted label", ylabel="True label")
        positions = np.arange(len(labels))
        axis.set_xticks(positions, labels, rotation=90, fontsize=max(4, min(9, 180 / max(len(labels), 1))))
        axis.set_yticks(positions, labels, fontsize=max(4, min(9, 180 / max(len(labels), 1))))
        figure.tight_layout()
        figure.savefig(results_dir / f"confusion_matrix_{target}.png", dpi=150)
        plt.close(figure)
        _save_roc_placeholder(target, results_dir)
    (results_dir / "metrics.json").write_text(json.dumps(jsonable(metrics), indent=2), encoding="utf-8")
    print(f"Saved metrics and plots to {results_dir}")
    return metrics


def _save_roc_placeholder(target: str, output_dir: Path) -> None:
    """Keep the evaluator output consistent; KMeans has no class probabilities."""
    figure, axis = plt.subplots(figsize=(5, 4))
    axis.text(0.5, 0.5, "ROC unavailable: KMeans has no class probabilities", ha="center", va="center")
    axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(output_dir / f"roc_{target}.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    evaluate()
