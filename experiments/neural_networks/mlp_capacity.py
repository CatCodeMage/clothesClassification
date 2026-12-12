"""How big should the MLP be? Train it at growing widths, with the training hyperparameters found by the
search fixed, and compare its macro F1 on the images it trained on with the held-out part of train.

Both low and close together: too small (underfitting). Train rising while held-out stops: big enough,
and beyond that it only memorises (overfitting). Every width is trained with several seeds, so the
plot shows how much a score moves from one run to another. Validation and test are not used.

Usage: python -m experiments.neural_networks.mlp_capacity
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from image_data import TrainingData, class_names_per_target, load_image_split, to_training_data
from networks import MultiHeadNetwork, available_device, build_network, macro_f1_per_target, train_with_early_stopping
from train_images import split_off_held_out

TRAINING_PARAMETERS = {"dropout": 0.1, "learning_rate": 3e-4}
HIDDEN_UNITS_BY_WIDTH = [(64, 32), (128, 64), (256, 128), (512, 256), (1024, 512), (2048, 1024), (4096, 2048)]
SEEDS = (42, 43, 44)
RESULTS_FILE = Path("experiments/neural_networks/mlp_capacity.csv")
PLOT_FILE = Path("experiments/neural_networks/mlp_capacity.png")
TRAIN_COLOR = "#2a6f97"
HELD_OUT_COLOR = "#e07a1f"

def measure_run(hidden_units: tuple[int, ...], seed: int, class_counts: dict[str, int], search_train: TrainingData, held_out: TrainingData) -> dict:
    """Train one MLP of this width from this seed and score its best epoch on the images it trained on and on the held-out ones."""
    torch.manual_seed(seed)
    network = build_network("mlp", class_counts, {"hidden_units": hidden_units, **TRAINING_PARAMETERS}).to(search_train.pixels.device)
    history = train_with_early_stopping(network, TRAINING_PARAMETERS["learning_rate"], search_train, held_out)
    run = {
        "hidden_units": str(hidden_units),
        "seed": seed,
        "weights": count_weights(network),
        "best_epoch": max(history, key=lambda epoch: epoch["mean"])["epoch"],
        "train_macro_f1": mean_macro_f1(network, search_train),
        "held_out_macro_f1": mean_macro_f1(network, held_out),
    }
    print(f"{run['hidden_units']} seed {seed}: train {run['train_macro_f1']:.3f}, held-out {run['held_out_macro_f1']:.3f} (best epoch {run['best_epoch']})")
    return run

def count_weights(network: MultiHeadNetwork) -> int:
    return sum(parameter.numel() for parameter in network.parameters())

def mean_macro_f1(network: MultiHeadNetwork, data: TrainingData) -> float:
    return float(np.mean(list(macro_f1_per_target(network, data).values())))

def summarise_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per width: the mean and the spread (standard deviation) of its seeds."""
    summary = runs.groupby(["weights", "hidden_units"], sort=True)[["train_macro_f1", "held_out_macro_f1"]].agg(["mean", "std"])
    summary.columns = [f"{score}_{statistic}" for score, statistic in summary.columns]
    return summary.reset_index()

def save_capacity_curve(summary: pd.DataFrame) -> None:
    """Mean macro F1 against the number of weights, with a band of one standard deviation between seeds.
    The gap between the lines is how much the MLP memorises; overlapping bands mean a tie."""
    figure, axes = plt.subplots(figsize=(9, 5))
    for score, label, color in (("train_macro_f1", "Train", TRAIN_COLOR), ("held_out_macro_f1", "Held-out", HELD_OUT_COLOR)):
        mean, spread = summary[f"{score}_mean"], summary[f"{score}_std"]
        axes.plot(summary["weights"], mean, marker="o", linewidth=2, markersize=8, color=color, label=label)
        axes.fill_between(summary["weights"], mean - spread, mean + spread, color=color, alpha=0.2)
        axes.annotate(label, (summary["weights"].iloc[-1], mean.iloc[-1]), xytext=(8, 0), textcoords="offset points", va="center")
    for _, row in summary.iterrows():
        axes.annotate(row["hidden_units"], (row["weights"], row["held_out_macro_f1_mean"]), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8, color="#555555")
    axes.set_xscale("log")
    axes.margins(x=0.08, y=0.12)
    axes.set_xlabel("Weights in the network (log scale)")
    axes.set_ylabel(f"Mean macro F1 of the three targets ({len(SEEDS)} seeds)")
    axes.set_title("MLP capacity: train against held-out macro F1")
    axes.grid(alpha=0.3)
    axes.legend(loc="upper left")
    figure.tight_layout()
    figure.savefig(PLOT_FILE, dpi=150)
    plt.close(figure)

if __name__ == "__main__":
    device = available_device()
    train = load_image_split("train")
    class_names = class_names_per_target(train)
    search_train, held_out = split_off_held_out(to_training_data(train, class_names, device))
    class_counts = {target: len(names) for target, names in class_names.items()}

    runs = pd.DataFrame([
        measure_run(hidden_units, seed, class_counts, search_train, held_out)
        for hidden_units in HIDDEN_UNITS_BY_WIDTH
        for seed in SEEDS
    ])
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    runs.to_csv(RESULTS_FILE, index=False)
    summary = summarise_runs(runs)
    save_capacity_curve(summary)
    print(summary.round(3).to_string(index=False))