"""The figures of the report that no other script makes, saved to report/figures/, plus a copy of the final
model's evaluation plots there so the report has every figure in one folder.

- attribute_associations.png: Cramer's V between every pair of categorical columns of train's styles.csv.
- colour_features.png: the colour feature experiment as bars.
- model_comparison.png: macro F1 of every model on validation (chooses) and on test (reports).
- cnn_training_history.png: held-out macro F1 per epoch of the CNN's best search run.
- svm_error_examples.png: test images the final model (the SVM) gets wrong, from its most common confusions.

Usage: python -m report.make_figures
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats.contingency import association

from common import DATASET_DIR, MODELS_DIR, TARGET_COLUMNS, features_for, features_path, labels_for, load_archive, load_model, load_pickle, predict_target

FIGURES_DIR = Path("report/figures")
TRAIN_STYLES = DATASET_DIR / "train" / "styles.csv"
CATEGORICAL_COLUMNS = ("gender", "masterCategory", "subCategory", "articleType", "baseColour", "season", "usage")
MODEL_COLORS = {"dummy": "#9e9e9e", "knn": "#2a6f97", "kmeans": "#4d9a5b", "svm": "#8a5cb8", "mlp_features": "#5c6f82",
                "mlp": "#e07a1f", "cnn": "#c2484d", "cnn_per_target": "#8f5a2a"}
FEATURE_MODELS = ("dummy", "knn", "kmeans", "svm", "mlp_features")
NETWORK_MODELS = ("mlp", "cnn", "cnn_per_target")
CHOSEN_COLOUR_FEATURES = "ResNet18 + RGB 8x8x8, with background"
ERROR_EXAMPLES_PER_TARGET = 6
FINAL_MODEL = "svm"
FINAL_MODEL_PLOTS = ("confusion_matrix", "roc", "pr")
# Figures other scripts make, copied so the report finds every figure in one folder. Missing ones (an
# experiment not run yet) are skipped.
OTHER_FIGURES = (
    "eda_plots/example_images.png",
    "eda_plots/class_distribution_subCategory.png",
    "eda_plots/class_distribution_articleType.png",
    "eda_plots/class_distribution_baseColour.png",
    "experiments/neural_networks/mlp_capacity.png",
    "experiments/neural_networks/mlp_augmentation.png",
    "experiments/neural_networks/cnn_augmentation.png",
    "experiments/neural_networks/mlp_target_sets.png",
    "experiments/neural_networks/cnn_target_sets.png",
    "experiments/data_amount/class_size.png",
    "experiments/data_amount/knn_learning_curve.png",
    "experiments/data_amount/mlp_learning_curve.png",
)

def save_figure(figure: plt.Figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(FIGURES_DIR / name, dpi=150)
    plt.close(figure)
    print(f"Saved {FIGURES_DIR / name}")

def save_attribute_associations() -> None:
    """Cramer's V of every pair of columns, each pair on the rows where both have a value."""
    styles = pd.read_csv(TRAIN_STYLES, usecols=list(CATEGORICAL_COLUMNS))
    strengths = pd.DataFrame(np.eye(len(CATEGORICAL_COLUMNS)), index=CATEGORICAL_COLUMNS, columns=CATEGORICAL_COLUMNS)
    for first, second in combinations(CATEGORICAL_COLUMNS, 2):
        both = styles[[first, second]].dropna()
        strengths.loc[first, second] = strengths.loc[second, first] = association(pd.crosstab(both[first], both[second]), method="cramer")
    figure, axes = plt.subplots(figsize=(7.5, 6.5))
    image = axes.imshow(strengths.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    axes.set_xticks(range(len(CATEGORICAL_COLUMNS)), CATEGORICAL_COLUMNS, rotation=45, ha="right")
    axes.set_yticks(range(len(CATEGORICAL_COLUMNS)), CATEGORICAL_COLUMNS)
    for row, column in np.ndindex(strengths.shape):
        value = strengths.iat[row, column]
        axes.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=9, color="white" if value > 0.6 else "black")
    figure.colorbar(image, ax=axes, label="Cramer's V (0 unrelated, 1 one fixes the other)")
    axes.set_title("Association between the categorical columns of train")
    save_figure(figure, "attribute_associations.png")

def save_colour_features() -> None:
    table = pd.read_csv("experiments/compare_colour_features.csv").sort_values("macro F1")
    figure, axes = plt.subplots(figsize=(9, 6))
    colors = ["#c2484d" if name == CHOSEN_COLOUR_FEATURES else "#2a6f97" for name in table["features"]]
    axes.barh(table["features"], table["macro F1"], color=colors)
    for position, score in enumerate(table["macro F1"]):
        axes.text(score + 0.002, position, f"{score:.3f}", va="center", fontsize=8)
    axes.set(xlabel="Validation macro F1 of baseColour (KNN, k = 15)", title="Colour features for baseColour (chosen one in red)")
    axes.tick_params(axis="y", labelsize=8)
    axes.grid(axis="x", alpha=0.3)
    axes.set_axisbelow(True)
    save_figure(figure, "colour_features.png")

def validation_macro_f1(model_name: str) -> dict[str, float] | None:
    """Feature models save it in their pickle; the networks' is the 'all classes' row of the class size analysis."""
    if model_name in FEATURE_MODELS:
        model_file = MODELS_DIR / f"{model_name}.pkl"
        return load_pickle(model_file).get("validation_macro_f1") if model_file.is_file() else None
    thresholds = pd.read_csv("experiments/data_amount/class_size_thresholds.csv")
    rows = thresholds[(thresholds["model"] == model_name) & (thresholds["minimum_train_images"] == 0)]
    return dict(zip(rows["target"], rows["macro_f1"])) if len(rows) else None

def test_macro_f1(model_name: str) -> dict[str, float] | None:
    metrics_file = Path(model_name) / "results" / "metrics.json"
    if not metrics_file.is_file():
        return None
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))["targets"]
    return {target: scores["macro_f1"] for target, scores in metrics.items()} if all("macro_f1" in scores for scores in metrics.values()) else None

def save_model_comparison() -> None:
    """Grouped bars per target, one bar per model with that score. Models without it are left out and named in the title."""
    figure, axes = plt.subplots(1, 2, figsize=(18, 5.5), sharey=True)
    for split_axes, (split_name, scores_of) in zip(axes, (("Validation (chooses the model)", validation_macro_f1), ("Test (reported once)", test_macro_f1))):
        scores = {model_name: scores_of(model_name) for model_name in (*FEATURE_MODELS, *NETWORK_MODELS)}
        present = {model_name: values for model_name, values in scores.items() if values}
        bar_width = 0.8 / len(present)
        for position, (model_name, values) in enumerate(present.items()):
            x = np.arange(len(TARGET_COLUMNS)) + (position - (len(present) - 1) / 2) * bar_width
            heights = [values[target] for target in TARGET_COLUMNS]
            split_axes.bar(x, heights, width=bar_width * 0.92, color=MODEL_COLORS[model_name], label=model_name)
            for bar_x, height in zip(x, heights):
                split_axes.text(bar_x, height + 0.01, f"{height:.2f}", ha="center", fontsize=6.5)
        missing = [model_name for model_name in scores if model_name not in present]
        split_axes.set_title(split_name + (f"\nnot available yet: {', '.join(missing)}" if missing else ""), fontsize=10)
        split_axes.set_xticks(range(len(TARGET_COLUMNS)), TARGET_COLUMNS)
        split_axes.grid(axis="y", alpha=0.3)
        split_axes.set_axisbelow(True)
        split_axes.legend(loc="upper right", fontsize=8)
    axes[0].set(ylabel="Macro F1", ylim=(0, 1))
    figure.suptitle("Macro F1 of every model per target")
    save_figure(figure, "model_comparison.png")

def save_cnn_training_history() -> None:
    history = pd.read_csv(Path("cnn") / "results" / "training_history.csv")
    figure, axes = plt.subplots(figsize=(9, 5))
    for column, color in zip((*TARGET_COLUMNS, "mean"), ("#2a6f97", "#e07a1f", "#4d9a5b", "black")):
        axes.plot(history["epoch"], history[column], marker="o", markersize=3, color=color, linestyle="--" if column == "mean" else "-", label=column)
    best_epoch = int(history.loc[history["mean"].idxmax(), "epoch"])
    axes.axvline(best_epoch, color="grey", linestyle=":", label=f"best epoch ({best_epoch})")
    axes.set(xlabel="Epoch", ylabel="Held-out macro F1", ylim=(0, 1), title="CNN: held-out macro F1 per epoch (stops 5 epochs after the best)")
    axes.grid(alpha=0.3)
    axes.legend(loc="lower right")
    save_figure(figure, "cnn_training_history.png")

def save_final_model_error_examples() -> None:
    """One row per target: one test image for each of the final model's most common confusions (true -> predicted).
    The baseColour archive has no grayscale images, so they are left out there as when the model is scored."""
    bundle = load_model(FINAL_MODEL)
    figure, axes = plt.subplots(len(TARGET_COLUMNS), ERROR_EXAMPLES_PER_TARGET, figsize=(ERROR_EXAMPLES_PER_TARGET * 2.1, len(TARGET_COLUMNS) * 3.2))
    for row_axes, target in zip(axes, TARGET_COLUMNS):
        test = load_archive(features_path("test", target))
        image_ids = np.asarray(test["id"]).astype(str)
        true_labels = labels_for(test, target)
        predicted_labels = predict_target(bundle, target, features_for(test))
        is_error = true_labels != predicted_labels
        confusions = Counter(zip(true_labels[is_error], predicted_labels[is_error])).most_common(ERROR_EXAMPLES_PER_TARGET)
        for axis, ((true_label, predicted_label), count) in zip(row_axes, confusions):
            example = np.flatnonzero(is_error & (true_labels == true_label) & (predicted_labels == predicted_label))[0]
            with Image.open(DATASET_DIR / "test" / "images" / f"{image_ids[example]}.jpg") as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(f"true: {true_label}\npredicted: {predicted_label}\n({count} test images)", fontsize=7.5)
            axis.set_axis_off()
        row_axes[0].text(-0.25, 0.5, target, transform=row_axes[0].transAxes, rotation=90, va="center", ha="right", fontsize=11, fontweight="bold")
    figure.suptitle(f"{FINAL_MODEL.upper()} on test: an example of each of its most common mistakes, per target")
    save_figure(figure, f"{FINAL_MODEL}_error_examples.png")

def copy_final_model_plots() -> None:
    for kind in FINAL_MODEL_PLOTS:
        for target in TARGET_COLUMNS:
            source = Path(FINAL_MODEL) / "results" / f"{kind}_{target}.png"
            shutil.copy2(source, FIGURES_DIR / f"{FINAL_MODEL}_{kind}_{target}.png")
    print(f"Copied the {FINAL_MODEL} evaluation plots to {FIGURES_DIR}")

def copy_other_figures() -> None:
    copied = [Path(path) for path in OTHER_FIGURES if Path(path).is_file()]
    for path in copied:
        shutil.copy2(path, FIGURES_DIR / path.name)
    print(f"Copied {len(copied)} of {len(OTHER_FIGURES)} figures from other scripts to {FIGURES_DIR}")

if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    save_attribute_associations()
    save_colour_features()
    save_model_comparison()
    save_cnn_training_history()
    save_final_model_error_examples()
    copy_final_model_plots()
    copy_other_figures()
