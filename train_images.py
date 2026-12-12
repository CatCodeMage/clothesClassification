"""Train a neural network directly on the images: one network with a head per target.

The hyperparameters are searched on train alone (part of it is held out to score them); the final
network is then trained on the whole of train, so validation stays untouched for comparing models.

Usage: python -m train_images mlp
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid
from torch import nn

from common import DATASET_DIR, IMAGE_FOLDER_OF_SPLIT, MODELS_DIR, TARGET_COLUMNS
from feature_extractor import IMAGENET_MEAN, IMAGENET_STD

IMAGE_SIZE = (60, 80)
NO_LABEL = -100
PIXELS_PER_IMAGE = IMAGE_SIZE[0] * IMAGE_SIZE[1] * 3
BATCH_SIZE = 256
MAX_EPOCHS = 40
EPOCHS_WITHOUT_IMPROVEMENT_LIMIT = 5
WEIGHT_DECAY = 0.01
SEARCH_HELD_OUT_SHARE = 0.2
RANDOM_STATE = 42
PARAMETER_GRIDS = {
    "mlp": {
        "hidden_units": [(512, 256), (1024, 512), (2048, 1024, 512)],
        "dropout": [0.1, 0.3],
        "learning_rate": [1e-3, 3e-4],
    },
}


@dataclass
class ImageSplit:
    ids: np.ndarray
    pixels: np.ndarray
    is_grayscale: np.ndarray
    labels: pd.DataFrame


@dataclass
class TrainingData:
    """Images already on the device, with their labels as class positions."""
    pixels: torch.Tensor
    labels: dict[str, torch.Tensor]

    def subset(self, rows: torch.Tensor) -> TrainingData:
        return TrainingData(self.pixels[rows], {target: codes[rows] for target, codes in self.labels.items()})


def load_image_split(split: str) -> ImageSplit:
    """Every image of a split with a baseColour, as RGB pixels of IMAGE_SIZE, and its three labels."""
    folder = DATASET_DIR / IMAGE_FOLDER_OF_SPLIT[split]
    styles = pd.read_csv(folder / "styles.csv", usecols=["id", *TARGET_COLUMNS]).dropna(subset=["baseColour"])
    pixels, is_grayscale = [], []
    for product_id in styles["id"]:
        with Image.open(folder / "images" / f"{product_id}.jpg") as image:
            is_grayscale.append(image.mode != "RGB")
            pixels.append(np.asarray(image.convert("RGB").resize(IMAGE_SIZE)))
    return ImageSplit(styles["id"].to_numpy(), np.stack(pixels), np.array(is_grayscale), styles[list(TARGET_COLUMNS)].reset_index(drop=True))


def class_names_per_target(train: ImageSplit) -> dict[str, list[str]]:
    """The classes each head predicts, in the order of its outputs: those seen in train."""
    return {target: sorted(train.labels[target].unique()) for target in TARGET_COLUMNS}


def encode_labels(split: ImageSplit, class_names: dict[str, list[str]]) -> dict[str, np.ndarray]:
    """Each label as the position of its class in class_names. Grayscale images get NO_LABEL for
    baseColour, the value PyTorch's loss skips, so they still train the other two heads."""
    encoded = {
        target: pd.Categorical(split.labels[target], categories=class_names[target]).codes.astype(np.int64)
        for target in TARGET_COLUMNS
    }
    encoded["baseColour"][split.is_grayscale] = NO_LABEL
    return encoded


def to_training_data(split: ImageSplit, class_names: dict[str, list[str]], device: torch.device) -> TrainingData:
    labels = {target: torch.from_numpy(codes).to(device) for target, codes in encode_labels(split, class_names).items()}
    return TrainingData(torch.from_numpy(split.pixels).to(device), labels)


class MultiHeadNetwork(nn.Module):
    """A body shared by every target, which turns an image into a vector, and one head per target
    that turns that vector into a score per class."""

    def __init__(self, body: nn.Module, body_output_size: int, class_counts: dict[str, int]):
        super().__init__()
        self.body = body
        self.heads = nn.ModuleDict({target: nn.Linear(body_output_size, count) for target, count in class_counts.items()})

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        shared = self.body(images)
        return {target: head(shared) for target, head in self.heads.items()}


def build_mlp(class_counts: dict[str, int], hidden_units: tuple[int, ...], dropout: float) -> MultiHeadNetwork:
    """An MLP on the raw pixels: the image flattened into one long vector, then fully connected layers."""
    layers, input_size = [nn.Flatten()], PIXELS_PER_IMAGE
    for units in hidden_units:
        layers += [nn.Linear(input_size, units), nn.ReLU(), nn.Dropout(dropout)]
        input_size = units
    return MultiHeadNetwork(nn.Sequential(*layers), input_size, class_counts)


NETWORK_BUILDERS = {"mlp": build_mlp}


def train_image_model(model_name: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = load_image_split("train")
    class_names = class_names_per_target(train)
    train_data = to_training_data(train, class_names, device)
    class_counts = {target: len(names) for target, names in class_names.items()}

    best_parameters, best_history = search_hyperparameters(model_name, class_counts, train_data)
    best_epoch_count = max(best_history, key=lambda epoch: epoch["mean"])["epoch"]
    print(f"Training the final {model_name} on the whole of train for {best_epoch_count} epochs with {best_parameters}")
    torch.manual_seed(RANDOM_STATE)
    network = build_network(model_name, class_counts, best_parameters).to(device)
    train_for_epochs(network, best_parameters["learning_rate"], train_data, best_epoch_count)

    validation = load_image_split("validation")
    validation_f1 = macro_f1_per_target(network, to_training_data(validation, class_names, device))
    print(f"Validation macro F1: {validation_f1}")
    save_network(model_name, network, class_names, best_parameters, best_history)


def search_hyperparameters(model_name: str, class_counts: dict[str, int], train_data: TrainingData) -> tuple[dict, list[dict]]:
    """Train one network per combination of PARAMETER_GRIDS[model_name] on part of train, scored on
    the rest by the mean macro F1 of the three targets. Returns the best combination and its epochs."""
    search_train, held_out = split_off_held_out(train_data)
    rows, histories = [], []
    for parameters in ParameterGrid(PARAMETER_GRIDS[model_name]):
        torch.manual_seed(RANDOM_STATE)
        network = build_network(model_name, class_counts, parameters).to(train_data.pixels.device)
        history = train_with_early_stopping(network, parameters["learning_rate"], search_train, held_out)
        best_epoch = max(history, key=lambda epoch: epoch["mean"])
        rows.append({**parameters, **best_epoch, "epochs_run": len(history)})
        histories.append(history)
        print(f"{parameters}: best mean macro F1 {best_epoch['mean']:.3f} at epoch {best_epoch['epoch']}")
    save_search_table(model_name, rows)
    best_row = max(range(len(rows)), key=lambda row: rows[row]["mean"])
    best_parameters = {name: rows[best_row][name] for name in PARAMETER_GRIDS[model_name]}
    return best_parameters, histories[best_row]


def split_off_held_out(train_data: TrainingData) -> tuple[TrainingData, TrainingData]:
    """A random SEARCH_HELD_OUT_SHARE of train to score the combinations on. It is not stratified:
    some classes have a single image, which a stratified split cannot place."""
    generator = torch.Generator().manual_seed(RANDOM_STATE)
    order = torch.randperm(len(train_data.pixels), generator=generator).to(train_data.pixels.device)
    held_out_count = int(len(order) * SEARCH_HELD_OUT_SHARE)
    return train_data.subset(order[held_out_count:]), train_data.subset(order[:held_out_count])


def build_network(model_name: str, class_counts: dict[str, int], parameters: dict) -> MultiHeadNetwork:
    architecture = {name: value for name, value in parameters.items() if name != "learning_rate"}
    return NETWORK_BUILDERS[model_name](class_counts, **architecture)


def train_with_early_stopping(network: MultiHeadNetwork, learning_rate: float, train_data: TrainingData, held_out: TrainingData) -> list[dict]:
    """Train until the held-out macro F1 (the mean of the three targets) has not improved for
    EPOCHS_WITHOUT_IMPROVEMENT_LIMIT epochs. Returns one row per epoch."""
    optimizer = build_optimizer(network, learning_rate)
    history, best_score, epochs_without_improvement = [], -1.0, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(network, optimizer, train_data)
        held_out_f1 = macro_f1_per_target(network, held_out)
        mean_f1 = float(np.mean(list(held_out_f1.values())))
        history.append({"epoch": epoch, "train_loss": train_loss, **held_out_f1, "mean": mean_f1})
        if mean_f1 > best_score:
            best_score, epochs_without_improvement = mean_f1, 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == EPOCHS_WITHOUT_IMPROVEMENT_LIMIT:
                break
    return history


def train_for_epochs(network: MultiHeadNetwork, learning_rate: float, train_data: TrainingData, epoch_count: int) -> None:
    optimizer = build_optimizer(network, learning_rate)
    for epoch in range(1, epoch_count + 1):
        print(f"epoch {epoch:2}: train loss {train_one_epoch(network, optimizer, train_data):.3f}")


def build_optimizer(network: MultiHeadNetwork, learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)


def train_one_epoch(network: MultiHeadNetwork, optimizer: torch.optim.Optimizer, train_data: TrainingData) -> float:
    """One pass over train in random batches; the loss is the sum of the three heads' losses."""
    network.train()
    loss_function = nn.CrossEntropyLoss(ignore_index=NO_LABEL)
    total_loss = 0.0
    for batch in torch.randperm(len(train_data.pixels), device=train_data.pixels.device).split(BATCH_SIZE):
        scores = network(to_network_input(train_data.pixels[batch]))
        loss = sum(loss_function(scores[target], train_data.labels[target][batch]) for target in TARGET_COLUMNS)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)
    return total_loss / len(train_data.pixels)


@torch.no_grad()
def predict_classes(network: MultiHeadNetwork, pixels: torch.Tensor) -> dict[str, np.ndarray]:
    """The position of the highest-scoring class of every image, per target."""
    network.eval()
    predictions = {target: [] for target in TARGET_COLUMNS}
    for batch in torch.arange(len(pixels), device=pixels.device).split(BATCH_SIZE):
        scores = network(to_network_input(pixels[batch]))
        for target in TARGET_COLUMNS:
            predictions[target].append(scores[target].argmax(dim=1).cpu())
    return {target: torch.cat(batches).numpy() for target, batches in predictions.items()}


def macro_f1_per_target(network: MultiHeadNetwork, data: TrainingData) -> dict[str, float]:
    predictions = predict_classes(network, data.pixels)
    scores = {}
    for target in TARGET_COLUMNS:
        labels = data.labels[target].cpu().numpy()
        has_label = labels != NO_LABEL
        scores[target] = float(f1_score(labels[has_label], predictions[target][has_label], average="macro", zero_division=0))
    return scores


def to_network_input(pixels: torch.Tensor) -> torch.Tensor:
    """uint8 images as (image, height, width, channel) to floats as (image, channel, height, width), the
    layout PyTorch expects, normalised with the ImageNet mean and spread the CNN was pretrained with."""
    images = pixels.permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=pixels.device).view(1, 3, 1, 1)
    spread = torch.tensor(IMAGENET_STD, device=pixels.device).view(1, 3, 1, 1)
    return (images - mean) / spread


def save_search_table(model_name: str, rows: list[dict]) -> None:
    """One row per combination: its parameters, its best epoch and the held-out macro F1 there."""
    results_dir = Path(model_name) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values("mean", ascending=False).to_csv(results_dir / "search.csv", index=False)


def save_network(model_name: str, network: MultiHeadNetwork, class_names: dict[str, list[str]], parameters: dict, history: list[dict]) -> None:
    """The weights go to models/<model>.pt with the class names each head's outputs stand for and the
    parameters to rebuild it; the epochs of the best search run go to <model>/results/training_history.csv."""
    path = MODELS_DIR / f"{model_name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_type": model_name, "class_names": class_names, "parameters": parameters, "weights": network.state_dict()}, path)
    pd.DataFrame(history).to_csv(Path(model_name) / "results" / "training_history.csv", index=False)
    print(f"Saved {model_name} to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search the hyperparameters of a network with a head per target, train it on the images and save it to models/<model>.pt.")
    parser.add_argument("model", choices=tuple(NETWORK_BUILDERS))
    train_image_model(parser.parse_args().model)