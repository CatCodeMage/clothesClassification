"""Train a neural network directly on the images: one network with a head per target.

The hyperparameters are searched on train alone (part of it is held out to score them); the final
network is then trained on the whole of train, so validation stays untouched for comparing models.

A variant of networks.NETWORK_VARIANTS (cnn_shape) is not searched again: it takes the best parameters
of its builder's search, finds its epoch count with one run on the same held-out part, and is then
trained on the whole of train like the others.

Usage: python -m train_images mlp
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ParameterGrid

from common import MODELS_DIR
from image_data import TrainingData, class_names_per_target, load_image_split, to_training_data
from networks import NETWORK_MODEL_NAMES, NETWORK_VARIANTS, MultiHeadNetwork, available_device, build_network, macro_f1_per_target, train_for_epochs, train_with_early_stopping



SEARCH_HELD_OUT_SHARE = 0.2
RANDOM_STATE = 42
PARAMETER_GRIDS = {
    "mlp": {
        "hidden_units": [(1024, 512)],
        "dropout": [0.0, 0.1, 0.3],
        "learning_rate": [1e-3, 3e-4, 1e-4],
    },
    "cnn": {
        "upscale": [1, 2, 3],
        "learning_rate": [3e-4, 1e-4, 3e-5],
    },
}

def train_image_model(model_name: str) -> None:
    device = available_device()
    train = load_image_split("train")
    class_names = class_names_per_target(train)
    train_data = to_training_data(train, class_names, device)
    class_counts = {target: len(names) for target, names in class_names.items()}

    builder_name = NETWORK_VARIANTS[model_name][0] if model_name in NETWORK_VARIANTS else model_name
    if model_name in NETWORK_VARIANTS:
        best_parameters, best_history = variant_parameters(model_name, class_counts, train_data)
    else:
        best_parameters, best_history = search_hyperparameters(model_name, class_counts, train_data)
    best_epoch_count = max(best_history, key=lambda epoch: epoch["mean"])["epoch"]
    print(f"Training the final {model_name} on the whole of train for {best_epoch_count} epochs with {best_parameters}")
    torch.manual_seed(RANDOM_STATE)
    network = build_network(builder_name, class_counts, best_parameters).to(device)

    train_for_epochs(network, best_parameters["learning_rate"], train_data, best_epoch_count, augmentation_of(best_parameters))

    validation = load_image_split("validation")
    validation_f1 = macro_f1_per_target(network, to_training_data(validation, class_names, device))
    print(f"Validation macro F1: {validation_f1}")
    save_network(model_name, builder_name, network, class_names, best_parameters, best_history)

def variant_parameters(model_name: str, class_counts: dict[str, int], train_data: TrainingData) -> tuple[dict, list[dict]]:
    """The best parameters of the builder's search with the variant's heads, and the epochs of one run
    with them on the search's held-out part, which gives the epoch count of the final training."""
    builder_name, targets = NETWORK_VARIANTS[model_name]
    parameters = {**best_search_parameters(builder_name), "targets": targets}
    search_train, held_out = split_off_held_out(train_data)
    torch.manual_seed(RANDOM_STATE)
    network = build_network(builder_name, class_counts, parameters).to(train_data.pixels.device)
    history = train_with_early_stopping(network, parameters["learning_rate"], search_train, held_out, augmentation_of(parameters))
    best_epoch = max(history, key=lambda epoch: epoch["mean"])
    print(f"{parameters}: best mean macro F1 {best_epoch['mean']:.3f} at epoch {best_epoch['epoch']}")
    save_search_table(model_name, [{**parameters, **best_epoch, "epochs_run": len(history)}])
    return parameters, history

def search_hyperparameters(model_name: str, class_counts: dict[str, int], train_data: TrainingData) -> tuple[dict, list[dict]]:
    """Train one network per combination of PARAMETER_GRIDS[model_name] on part of train, scored on
    the rest by the mean macro F1 of the three targets. Returns the best combination and its epochs."""
    search_train, held_out = split_off_held_out(train_data)
    rows, histories = [], []
    for parameters in ParameterGrid(PARAMETER_GRIDS[model_name]):
        torch.manual_seed(RANDOM_STATE)
        network = build_network(model_name, class_counts, parameters).to(train_data.pixels.device)
        history = train_with_early_stopping(network, parameters["learning_rate"], search_train, held_out, augmentation_of(parameters))
        best_epoch = max(history, key=lambda epoch: epoch["mean"])
        rows.append({**parameters, **best_epoch, "epochs_run": len(history)})
        histories.append(history)
        print(f"{parameters}: best mean macro F1 {best_epoch['mean']:.3f} at epoch {best_epoch['epoch']}")
    save_search_table(model_name, rows)
    best_row = max(range(len(rows)), key=lambda row: rows[row]["mean"])
    best_parameters = {name: rows[best_row][name] for name in PARAMETER_GRIDS[model_name]}
    return best_parameters, histories[best_row]

def augmentation_of(parameters: dict) -> str:
    """The augmentation a combination trains with; grids without that entry (the MLP's) train without it."""
    return parameters.get("augmentation", "none")

def split_off_held_out(train_data: TrainingData) -> tuple[TrainingData, TrainingData]:
    """A random SEARCH_HELD_OUT_SHARE of train to score the combinations on. It is not stratified:
    some classes have a single image, which a stratified split cannot place."""
    generator = torch.Generator().manual_seed(RANDOM_STATE)
    order = torch.randperm(len(train_data.pixels), generator=generator).to(train_data.pixels.device)
    held_out_count = int(len(order) * SEARCH_HELD_OUT_SHARE)
    return train_data.subset(order[held_out_count:]), train_data.subset(order[:held_out_count])

def save_search_table(model_name: str, rows: list[dict]) -> None:
    """One row per combination: its parameters, its best epoch and the held-out macro F1 there."""
    results_dir = Path(model_name) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("mean", ascending=False).to_csv(results_dir / "search.csv", index=False)

def best_search_parameters(model_name: str) -> dict:
    """The best combination of <model_name>/results/search.csv, as the search used it, so experiments
    can start from it without copying numbers by hand."""
    best_row = pd.read_csv(Path(model_name) / "results" / "search.csv").iloc[0]
    return {name: parse_csv_value(best_row[name]) for name in PARAMETER_GRIDS[model_name]}

def parse_csv_value(value):
    """Tuples such as hidden_units come back from the CSV as text, and numbers as numpy numbers."""
    if isinstance(value, str):
        return ast.literal_eval(value) if value.startswith("(") else value
    return value.item() if isinstance(value, np.generic) else value

def save_network(model_name: str, builder_name: str, network: MultiHeadNetwork, class_names: dict[str, list[str]], parameters: dict, history: list[dict]) -> None:
    """The weights go to models/<model>.pt with the class names each head's outputs stand for and the
    parameters to rebuild it; the epochs of the best search run go to <model>/results/training_history.csv."""
    path = MODELS_DIR / f"{model_name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_type": builder_name, "class_names": class_names, "parameters": parameters, "weights": network.state_dict()}, path)
    pd.DataFrame(history).to_csv(Path(model_name) / "results" / "training_history.csv", index=False)
    print(f"Saved {model_name} to {path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search the hyperparameters of a network with a head per target, train it on the images and save it to models/<model>.pt.")
    parser.add_argument("model", choices=NETWORK_MODEL_NAMES)
    train_image_model(parser.parse_args().model)