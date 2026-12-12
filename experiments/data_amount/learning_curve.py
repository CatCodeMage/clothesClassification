"""Would more data help? The same model, with its best parameters fixed, is trained on growing shares of
train and scored on validation. If the macro F1 is still rising with the whole of train, more images
would help; if it is flat, the model is the limit. The classes are also split by their train images in
the whole of train (rare: fewer than RARE_CLASS_LIMIT), to see which ones gain from more data. Nothing is
chosen with these scores.

The networks keep the held-out part of train used by their search for early stopping, and take their
share from the rest; KNN takes its share from the whole of train.

Usage: python -m experiments.data_amount.learning_curve knn --seeds 42 43 44
       python -m experiments.data_amount.learning_curve mlp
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

from common import TARGET_COLUMNS, features_for, features_path, labels_for, load_archive, load_model
from experiments.data_amount.class_size import per_class_scores, train_class_counts
from image_data import TrainingData, class_names_per_target, load_image_split, to_training_data
from networks import NETWORK_BUILDERS, available_device, build_network, predict_classes, train_with_early_stopping
from train_features import build_estimator
from train_images import augmentation_of, best_search_parameters, split_off_held_out

RESULTS_DIR = Path("experiments/data_amount")
TRAIN_SHARES = (0.1, 0.25, 0.5, 1.0)
DEFAULT_SEEDS = (42,)
RARE_CLASS_LIMIT = 50
CLASS_GROUPS = {"all classes": "#2a6f97", f"rare (< {RARE_CLASS_LIMIT} train images)": "#c2484d", f"common (>= {RARE_CLASS_LIMIT})": "#4d9a5b"}

def scores_by_class_group(class_scores: pd.DataFrame, full_train_counts: Counter) -> dict[str, float]:
    """Macro F1 of every class, of the rare ones and of the common ones. A class is rare by its images in
    the whole of train, so each group holds the same classes at every share."""
    is_rare = np.array([full_train_counts[name] < RARE_CLASS_LIMIT for name in class_scores["class"]])
    rare_name, common_name = list(CLASS_GROUPS)[1:]
    return {
        "all classes": class_scores["f1"].mean(),
        rare_name: class_scores.loc[is_rare, "f1"].mean(),
        common_name: class_scores.loc[~is_rare, "f1"].mean(),
    }

def knn_learning_curve(seeds: tuple[int, ...]) -> list[dict]:
    """KNN with the parameters of models/knn.pkl, fitted on each share of train's feature rows."""
    best_parameters = load_model("knn")["best_parameters"]
    runs = []
    for target in TARGET_COLUMNS:
        train, validation = load_archive(features_path("train", target)), load_archive(features_path("validation", target))
        train_features, train_labels = features_for(train), labels_for(train, target)
        validation_features, validation_labels = features_for(validation), labels_for(validation, target)
        full_train_counts = Counter(train_labels)
        for seed in seeds:
            for share in TRAIN_SHARES:
                rows = np.random.default_rng(seed).permutation(len(train_labels))[: int(len(train_labels) * share)]
                estimator = build_estimator("knn", class_count=len(full_train_counts)).set_params(**best_parameters[target])
                estimator.fit(train_features[rows], train_labels[rows])
                class_scores = per_class_scores(validation_labels, estimator.predict(validation_features), Counter(train_labels[rows]))
                runs.append(run_row(target, seed, share, len(rows), class_scores, full_train_counts))
    return runs

def network_learning_curve(model_name: str, seeds: tuple[int, ...]) -> list[dict]:
    """The network with the best parameters of its search, trained with early stopping on each share."""
    parameters = best_search_parameters(model_name)
    print(f"{model_name} with the best parameters of its search: {parameters}")
    device = available_device()
    train = load_image_split("train")
    class_names = class_names_per_target(train)
    class_counts = {target: len(names) for target, names in class_names.items()}
    search_train, held_out = split_off_held_out(to_training_data(train, class_names, device))
    validation = load_image_split("validation")
    full_train_counts = {target: train_class_counts(target) for target in TARGET_COLUMNS}
    runs = []
    for seed in seeds:
        for share in TRAIN_SHARES:
            generator = torch.Generator().manual_seed(seed)
            rows = torch.randperm(len(search_train.pixels), generator=generator)[: int(len(search_train.pixels) * share)].to(device)
            torch.manual_seed(seed)
            network = build_network(model_name, class_counts, parameters).to(device)
            train_with_early_stopping(network, parameters["learning_rate"], search_train.subset(rows), held_out, augmentation_of(parameters))
            predicted_positions = predict_classes(network, torch.from_numpy(validation.pixels).to(device))
            for target in TARGET_COLUMNS:
                class_scores = network_class_scores(validation, predicted_positions[target], class_names[target], search_train.subset(rows), target)
                runs.append(run_row(target, seed, share, len(rows), class_scores, full_train_counts[target]))
    return runs

def network_class_scores(validation, predicted_positions: np.ndarray, class_names: list[str], share_train: TrainingData, target: str) -> pd.DataFrame:
    """Per-class F1 on validation, leaving the grayscale images out of baseColour as when the networks are scored."""
    has_label = ~validation.is_grayscale if target == "baseColour" else np.ones(len(validation.ids), dtype=bool)
    true_labels = validation.labels[target].to_numpy().astype(str)[has_label]
    predicted_labels = np.array(class_names)[predicted_positions][has_label]
    share_codes = share_train.labels[target].cpu().numpy()
    share_counts = Counter(class_names[code] for code in share_codes if code >= 0)
    return per_class_scores(true_labels, predicted_labels, share_counts)

def run_row(target: str, seed: int, share: float, train_images: int, class_scores: pd.DataFrame, full_train_counts: Counter) -> dict:
    row = {"target": target, "seed": seed, "train_share": share, "train_images": train_images, **scores_by_class_group(class_scores, full_train_counts)}
    print(f"{target}, seed {seed}, {share:.0%} of train ({train_images} images): " + ", ".join(f"{group} {row[group]:.3f}" for group in CLASS_GROUPS))
    return row

def save_learning_curve_plot(runs: pd.DataFrame, model_name: str, path: Path) -> None:
    """One panel per target: validation macro F1 against the train images used, one line per class group,
    with a band of one standard deviation over the seeds when there are several."""
    figure, axes = plt.subplots(1, len(TARGET_COLUMNS), figsize=(16, 5))
    for target_axes, target in zip(axes, TARGET_COLUMNS):
        target_runs = runs[runs["target"] == target].groupby("train_images")[list(CLASS_GROUPS)]
        means, spreads = target_runs.mean(), target_runs.std().fillna(0)
        for group, color in CLASS_GROUPS.items():
            target_axes.plot(means.index, means[group], marker="o", color=color, label=group)
            target_axes.fill_between(means.index, means[group] - spreads[group], means[group] + spreads[group], color=color, alpha=0.15)
        target_axes.set(xscale="log", xlabel="Train images used (log scale)", ylabel="Validation macro F1", title=target, ylim=(0, 1))
        target_axes.set_xticks(means.index, [f"{images:,}" for images in means.index])
        target_axes.minorticks_off()
        target_axes.grid(alpha=0.3)
        target_axes.set_axisbelow(True)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(CLASS_GROUPS))
    figure.suptitle(f"{model_name.upper()}: validation macro F1 when trained on growing shares of train")
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    figure.savefig(path, dpi=150)
    plt.close(figure)

def measure_learning_curve(model_name: str, seeds: tuple[int, ...]) -> None:
    runs = pd.DataFrame(knn_learning_curve(seeds) if model_name == "knn" else network_learning_curve(model_name, seeds))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(RESULTS_DIR / f"{model_name}_learning_curve.csv", index=False)
    save_learning_curve_plot(runs, model_name, RESULTS_DIR / f"{model_name}_learning_curve.png")
    print(runs.groupby(["target", "train_share"])[list(CLASS_GROUPS)].mean().round(3).to_string())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model on growing shares of train and score it on validation.")
    parser.add_argument("model", choices=("knn", *NETWORK_BUILDERS))
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    arguments = parser.parse_args()
    measure_learning_curve(arguments.model, tuple(arguments.seeds))
