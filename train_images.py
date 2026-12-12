"""Train a neural network directly on the images: one network with a head per target.

Usage: python -m train_images mlp
"""

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch import nn
import argparse
from pathlib import Path

from common import DATASET_DIR, IMAGE_FOLDER_OF_SPLIT, MODELS_DIR, TARGET_COLUMNS
from feature_extractor import IMAGENET_MEAN, IMAGENET_STD

IMAGE_SIZE = (60, 80)
NO_LABEL = -100
PIXELS_PER_IMAGE = IMAGE_SIZE[0] * IMAGE_SIZE[1] * 3
MLP_HIDDEN_UNITS = (512, 256)
DROPOUT = 0.3
BATCH_SIZE = 256
LEARNING_RATE = 1e-3
MAX_EPOCHS = 40
EPOCHS_WITHOUT_IMPROVEMENT_LIMIT = 5
WEIGHT_DECAY = 0.01
RANDOM_STATE = 42

@dataclass
class ImageSplit:
    ids: np.ndarray
    pixels: np.ndarray
    is_grayscale: np.ndarray
    labels: pd.DataFrame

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
    return {target: sorted(train.labels[target].unique()) for target in TARGET_COLUMNS}

def encode_labels(split: ImageSplit, class_names: dict[str, list[str]]) -> dict[str, np.ndarray]: 
    encoded = {
        target: pd.Categorical(split.labels[target], categories=class_names[target]).codes.astype(np.int64)
        for target in TARGET_COLUMNS
    }
    encoded["baseColour"][split.is_grayscale] = NO_LABEL
    return encoded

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

def build_mlp(class_counts: dict[str, int]) -> MultiHeadNetwork:
    """An MLP on the raw pixels: the image flattened into one long vector, then fully connected layers."""
    layers, input_size = [nn.Flatten()], PIXELS_PER_IMAGE
    for hidden_units in MLP_HIDDEN_UNITS:
        layers += [nn.Linear(input_size, hidden_units), nn.ReLU(), nn.Dropout(DROPOUT)]
        input_size = hidden_units
    return MultiHeadNetwork(nn.Sequential(*layers), input_size, class_counts)

def train_network(network: MultiHeadNetwork, train_pixels: torch.Tensor, train_labels: dict[str, torch.Tensor],
                  validation_pixels: torch.Tensor, validation_labels: dict[str, np.ndarray]) -> list[dict]:
    """Train until the validation macro F1 (the mean of the three targets) stops improving, and keep
    the weights of the best epoch. Returns one row per epoch."""
    optimizer = torch.optim.AdamW(network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    loss_function = nn.CrossEntropyLoss(ignore_index=NO_LABEL)
    history, best_score, best_weights, epochs_without_improvement = [], -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(network, optimizer, loss_function, train_pixels, train_labels)
        validation_f1 = validation_macro_f1(network, validation_pixels, validation_labels)
        mean_f1 = float(np.mean(list(validation_f1.values())))
        history.append({"epoch": epoch, "train_loss": train_loss, **validation_f1, "mean": mean_f1})
        print(f"epoch {epoch:2}: train loss {train_loss:.3f}, validation macro F1 "
              + ", ".join(f"{target} {score:.3f}" for target, score in validation_f1.items()) + f", mean {mean_f1:.3f}")
        if mean_f1 > best_score:
            best_score, best_weights, epochs_without_improvement = mean_f1, copy.deepcopy(network.state_dict()), 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == EPOCHS_WITHOUT_IMPROVEMENT_LIMIT:
                break
    network.load_state_dict(best_weights)
    return history

def train_one_epoch(network: MultiHeadNetwork, optimizer, loss_function, pixels: torch.Tensor, labels: dict[str, torch.Tensor]) -> float:
    """One pass over train in random batches; the loss is the sum of the three heads' losses."""
    network.train()
    total_loss = 0.0
    for batch in torch.randperm(len(pixels), device=pixels.device).split(BATCH_SIZE):
        scores = network(to_network_input(pixels[batch]))
        loss = sum(loss_function(scores[target], labels[target][batch]) for target in TARGET_COLUMNS)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)
    return total_loss / len(pixels)

# Decoretor that allows to not save data in predict as it were in training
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

def validation_macro_f1(network: MultiHeadNetwork, pixels: torch.Tensor, labels: dict[str, np.ndarray]) -> dict[str, float]:
    predictions = predict_classes(network, pixels)
    scores = {}
    for target in TARGET_COLUMNS:
        has_label = labels[target] != NO_LABEL
        scores[target] = float(f1_score(labels[target][has_label], predictions[target][has_label], average="macro", zero_division=0))
    return scores

def to_network_input(pixels: torch.Tensor) -> torch.Tensor:
    """uint8 images as (image, height, width, channel) to floats as (image, channel, height, width), the
    layout PyTorch expects, normalised with the ImageNet mean and spread the CNN was pretrained with."""
    images = pixels.permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=pixels.device).view(1, 3, 1, 1)
    spread = torch.tensor(IMAGENET_STD, device=pixels.device).view(1, 3, 1, 1)
    return (images - mean) / spread

def train_image_model(model_name: str) -> None:
    torch.manual_seed(RANDOM_STATE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = load_image_split("train")
    validation = load_image_split("validation")
    class_names = class_names_per_target(train)
    train_labels = {target: torch.from_numpy(codes).to(device) for target, codes in encode_labels(train, class_names).items()}
    network = NETWORK_BUILDERS[model_name]({target: len(names) for target, names in class_names.items()}).to(device)
    history = train_network(
        network,
        torch.from_numpy(train.pixels).to(device), train_labels,
        torch.from_numpy(validation.pixels).to(device), encode_labels(validation, class_names),
    )
    save_network(model_name, network, class_names, history)

def save_network(model_name: str, network: MultiHeadNetwork, class_names: dict[str, list[str]], history: list[dict]) -> None:
    path = MODELS_DIR / f"{model_name}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_type": model_name, "class_names": class_names, "weights": network.state_dict()}, path)
    results_dir = Path(model_name) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(results_dir / "training_history.csv", index=False)
    print(f"Saved {model_name} to {path}")

NETWORK_BUILDERS = {"mlp": build_mlp}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a network with a head per target on the images and save it to models/<model>.pt.")
    parser.add_argument("model", choices=tuple(NETWORK_BUILDERS))
    train_image_model(parser.parse_args().model)