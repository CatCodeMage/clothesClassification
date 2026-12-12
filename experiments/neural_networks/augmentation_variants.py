"""Does data augmentation help the network? Train it with every variant of augmentation.AUGMENTATIONS,
with the best parameters of its search fixed, and compare macro F1 on the images it trained on with the
held-out part of train. Augmentation should narrow the gap between them (less memorising) without
lowering held-out. Validation and test are not used.

Usage: python -m experiments.neural_networks.augmentation_variants cnn [--seeds 42 43 44]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from augmentation import AUGMENTATIONS
from common import TARGET_COLUMNS
from image_data import TrainingData, class_names_per_target, load_image_split, to_training_data
from networks import NETWORK_BUILDERS, available_device, build_network, macro_f1_per_target, train_with_early_stopping
from train_images import best_search_parameters, split_off_held_out

DEFAULT_SEEDS = (42, 43, 44)
RESULTS_DIR = Path("experiments/neural_networks")
TRAIN_COLOR = "#2a6f97"
HELD_OUT_COLOR = "#e07a1f"

def measure_run(model_name: str, parameters: dict, augmentation: str, seed: int, class_counts: dict[str, int], search_train: TrainingData, held_out: TrainingData) -> dict:
    """Train the network with one augmentation from one seed and score its best epoch. The training images
    are scored as they are, without augmentation, so both scores read the same kind of image."""
    torch.manual_seed(seed)
    network = build_network(model_name, class_counts, parameters).to(search_train.pixels.device)
    history = train_with_early_stopping(network, parameters["learning_rate"], search_train, held_out, augmentation)
    train_f1 = macro_f1_per_target(network, search_train)
    held_out_f1 = macro_f1_per_target(network, held_out)
    run = {
        "augmentation": augmentation,
        "seed": seed,
        "best_epoch": max(history, key=lambda epoch: epoch["mean"])["epoch"],
        "train_mean": float(np.mean(list(train_f1.values()))),
        "held_out_mean": float(np.mean(list(held_out_f1.values()))),
        **{f"held_out_{target}": score for target, score in held_out_f1.items()},
    }
    print(f"{augmentation}, seed {seed}: train {run['train_mean']:.3f}, held-out {run['held_out_mean']:.3f} (best epoch {run['best_epoch']})")
    return run

def save_augmentation_plot(runs: pd.DataFrame, model_name: str, path: Path) -> None:
    """For each augmentation, the mean macro F1 of the three targets on train and on held-out: the mean
    over the seeds, with a line of one standard deviation. The gap between the bars is how much it memorises."""
    figure, axes = plt.subplots(figsize=(8, 5))
    bar_width = 0.38
    positions = np.arange(len(AUGMENTATIONS))
    for offset, (score, label, color) in zip((-0.5, 0.5), (("train_mean", "Train", TRAIN_COLOR), ("held_out_mean", "Held-out", HELD_OUT_COLOR))):
        grouped = runs.groupby("augmentation")[score].agg(["mean", "std"]).reindex(list(AUGMENTATIONS))
        axes.bar(positions + offset * bar_width, grouped["mean"], width=bar_width * 0.95, yerr=grouped["std"], color=color, capsize=3, label=label)
    axes.set_xticks(positions, [name.replace("_", " ") for name in AUGMENTATIONS])
    axes.set_ylabel("Mean macro F1 of the three targets")
    axes.set_title(f"{model_name.upper()}: data augmentation, train against held-out")
    axes.grid(axis="y", alpha=0.3)
    axes.set_axisbelow(True)
    axes.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)

def compare_augmentations(model_name: str, seeds: tuple[int, ...]) -> None:
    # The augmentation of the search, if it had one, is replaced by each variant in turn.
    parameters = {name: value for name, value in best_search_parameters(model_name).items() if name != "augmentation"}
    print(f"{model_name} with the best parameters of its search: {parameters}")
    device = available_device()
    train = load_image_split("train")
    class_names = class_names_per_target(train)
    search_train, held_out = split_off_held_out(to_training_data(train, class_names, device))
    class_counts = {target: len(names) for target, names in class_names.items()}

    runs = pd.DataFrame([
        measure_run(model_name, parameters, augmentation, seed, class_counts, search_train, held_out)
        for augmentation in AUGMENTATIONS
        for seed in seeds
    ])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(RESULTS_DIR / f"{model_name}_augmentation.csv", index=False)
    save_augmentation_plot(runs, model_name, RESULTS_DIR / f"{model_name}_augmentation.png")
    score_columns = ["train_mean", "held_out_mean", *(f"held_out_{target}" for target in TARGET_COLUMNS)]
    print(runs.groupby("augmentation", sort=False)[score_columns].agg(["mean", "std"]).round(3).to_string())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the data augmentation variants on a network.")
    parser.add_argument("model", choices=tuple(NETWORK_BUILDERS))
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    arguments = parser.parse_args()
    compare_augmentations(arguments.model, tuple(arguments.seeds))