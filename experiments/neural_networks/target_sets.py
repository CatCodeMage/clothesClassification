"""Is one network for the three targets better than networks for some of them? Train the network with
each set of heads in TARGET_SETS, with the best parameters of its search fixed, and compare the
held-out macro F1 of every target. A shared body can help (learning subCategory also teaches the shapes
articleType needs) or get in the way (the colour head pulls the body towards colour). Validation and
test are not used.

Usage: python -m experiments.neural_networks.target_sets mlp [--seeds 42 43 44]
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from common import TARGET_COLUMNS
from image_data import TrainingData, class_names_per_target, load_image_split, to_training_data
from networks import NETWORK_BUILDERS, available_device, build_network, macro_f1_per_target, train_with_early_stopping
from train_images import PARAMETER_GRIDS, augmentation_of, split_off_held_out

TARGET_SETS = {
    "all three": ("subCategory", "articleType", "baseColour"),
    "shape": ("subCategory", "articleType"),
    "subCategory only": ("subCategory",),
    "articleType only": ("articleType",),
    "baseColour only": ("baseColour",),
}
DEFAULT_SEEDS = (42, 43, 44)
RESULTS_DIR = Path("experiments/neural_networks")
# One fixed colour per target set, in the order of TARGET_SETS, so a set keeps its colour in every group.
TARGET_SET_COLORS = ("#2a6f97", "#e07a1f", "#4d9a5b", "#8a5cb8", "#c2484d")

def best_search_parameters(model_name: str) -> dict:
    """The best combination of <model_name>/results/search.csv, written by train_images."""
    best_row = pd.read_csv(Path(model_name) / "results" / "search.csv").iloc[0]
    return {name: parse_csv_value(best_row[name]) for name in PARAMETER_GRIDS[model_name]}

def parse_csv_value(value):
    """A value as the search used it: tuples such as hidden_units come back from the CSV as text."""
    if isinstance(value, str):
        return ast.literal_eval(value) if value.startswith("(") else value
    return value.item() if isinstance(value, np.generic) else value

def measure_run(model_name: str, parameters: dict, set_name: str, seed: int, class_counts: dict[str, int], search_train: TrainingData, held_out: TrainingData) -> dict:
    """Train the network with the heads of one target set from one seed and score its best epoch on held-out."""
    torch.manual_seed(seed)
    network = build_network(model_name, class_counts, {**parameters, "targets": TARGET_SETS[set_name]}).to(search_train.pixels.device)
    history = train_with_early_stopping(network, parameters["learning_rate"], search_train, held_out, augmentation_of(parameters))
    run = {
        "target_set": set_name,
        "seed": seed,
        "best_epoch": max(history, key=lambda epoch: epoch["mean"])["epoch"],
        **macro_f1_per_target(network, held_out),
    }
    scores = ", ".join(f"{target} {run[target]:.3f}" for target in TARGET_SETS[set_name])
    print(f"{set_name}, seed {seed}: {scores} (best epoch {run['best_epoch']})")
    return run

def save_target_set_plot(runs: pd.DataFrame, model_name: str, path: Path) -> None:
    """One group of bars per target, one bar per target set that predicts it: mean held-out macro F1
    over the seeds, with a line of one standard deviation."""
    figure, axes = plt.subplots(figsize=(9, 5))
    set_colors = dict(zip(TARGET_SETS, TARGET_SET_COLORS))
    bar_width = 0.8 / max(len(sets_predicting(target)) for target in TARGET_COLUMNS)
    for target_position, target in enumerate(TARGET_COLUMNS):
        set_names = sets_predicting(target)
        for bar_position, set_name in enumerate(set_names):
            scores = runs.loc[runs["target_set"] == set_name, target]
            x = target_position + (bar_position - (len(set_names) - 1) / 2) * bar_width
            is_first_bar_of_set = target == TARGET_SETS[set_name][0]
            axes.bar(x, scores.mean(), width=bar_width * 0.9, yerr=scores.std(), color=set_colors[set_name],
                     capsize=3, label=set_name if is_first_bar_of_set else None)
    axes.set_xticks(range(len(TARGET_COLUMNS)), TARGET_COLUMNS)
    axes.set_ylabel("Held-out macro F1")
    axes.set_title(f"{model_name.upper()}: one network for every target against networks for some of them")
    axes.grid(axis="y", alpha=0.3)
    axes.set_axisbelow(True)
    axes.legend(title="Heads of the network", loc="upper right")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)

def sets_predicting(target: str) -> list[str]:
    return [set_name for set_name, targets in TARGET_SETS.items() if target in targets]

def compare_target_sets(model_name: str, seeds: tuple[int, ...]) -> None:
    parameters = best_search_parameters(model_name)
    print(f"{model_name} with the best parameters of its search: {parameters}")
    device = available_device()
    train = load_image_split("train")
    class_names = class_names_per_target(train)
    search_train, held_out = split_off_held_out(to_training_data(train, class_names, device))
    class_counts = {target: len(names) for target, names in class_names.items()}

    runs = pd.DataFrame([
        measure_run(model_name, parameters, set_name, seed, class_counts, search_train, held_out)
        for set_name in TARGET_SETS
        for seed in seeds
    ])
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runs.to_csv(RESULTS_DIR / f"{model_name}_target_sets.csv", index=False)
    save_target_set_plot(runs, model_name, RESULTS_DIR / f"{model_name}_target_sets.png")
    print(runs.groupby("target_set", sort=False)[list(TARGET_COLUMNS)].agg(["mean", "std"]).round(3).to_string())

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare one network for the three targets with networks for some of them.")
    parser.add_argument("model", choices=tuple(NETWORK_BUILDERS))
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    arguments = parser.parse_args()
    compare_target_sets(arguments.model, tuple(arguments.seeds))
