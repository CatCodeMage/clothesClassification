"""The neural networks (a shared body with one head per target) and how they are trained and used to predict."""

from __future__ import annotations

import copy
import json
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torchvision import models

from augmentation import augment_batch
from common import MODELS_DIR
from image_data import IMAGE_SIZE, NO_LABEL, TrainingData, to_network_input

PIXELS_PER_IMAGE = IMAGE_SIZE[0] * IMAGE_SIZE[1] * 3
BATCH_SIZE = 256
MAX_EPOCHS = 100
EPOCHS_WITHOUT_IMPROVEMENT_LIMIT = 5
WEIGHT_DECAY = 0.01
# Parameters the network builders do not take: how a network is trained, and which heads it has.
NOT_BUILDER_PARAMETERS = {"learning_rate", "augmentation", "targets"}

class MultiHeadNetwork(nn.Module):
    """A body shared by every target, which turns an image into a vector, and one head per target
    that turns that vector into a score per class."""

    def __init__(self, body: nn.Module, body_output_size: int, class_counts: dict[str, int]):
        super().__init__()
        self.body = body
        self.heads = nn.ModuleDict({target: nn.Linear(body_output_size, count) for target, count in class_counts.items()})

    @property
    def targets(self) -> list[str]:
        return list(self.heads)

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

def build_cnn(class_counts: dict[str, int], upscale: int) -> MultiHeadNetwork:
    """ResNet18 pretrained on ImageNet, fine-tuned whole: its convolutional layers are the body and its
    last layer is replaced by our heads. The 60x80 images can be enlarged first by upscale, because
    ResNet18 shrinks them 32 times and at the original size only a 2x3 grid is left at its end."""
    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    body_output_size = resnet.fc.in_features
    resnet.fc = nn.Identity()
    body = nn.Sequential(nn.Upsample(scale_factor=upscale, mode="bilinear"), resnet)
    return MultiHeadNetwork(body, body_output_size, class_counts)

NETWORK_BUILDERS = {"mlp": build_mlp, "cnn": build_cnn}
# The heads a network can be trained with. The target-set experiment compares them, and the CNN keeps,
# for each target, the set that scored best (train_cnn_per_target.py).
ALL_TARGETS_SET = "all three"
TARGET_SETS = {
    ALL_TARGETS_SET: ("subCategory", "articleType", "baseColour"),
    "shape": ("subCategory", "articleType"),
    "subCategory only": ("subCategory",),
    "articleType only": ("articleType",),
    "baseColour only": ("baseColour",),
}
# A network saved with a target set of its own: name -> (builder, targets). The one with every target is
# saved under the builder's own name (models/cnn.pt).
PER_TARGET_NETWORK = "cnn_per_target"

def network_name_for(builder_name: str, set_name: str) -> str:
    """cnn for every target, cnn_shape for the two shape targets, cnn_baseColour for colour alone."""
    return builder_name if set_name == ALL_TARGETS_SET else f"{builder_name}_{set_name.removesuffix(' only')}"

NETWORK_VARIANTS = {network_name_for("cnn", set_name): ("cnn", targets) for set_name, targets in TARGET_SETS.items() if set_name != ALL_TARGETS_SET}
NETWORK_MODEL_NAMES = tuple(NETWORK_BUILDERS) + tuple(NETWORK_VARIANTS) + (PER_TARGET_NETWORK,)

def per_target_choice(model_name: str) -> dict[str, str]:
    """The network each target is predicted by, as train_cnn_per_target.py saved it."""
    return json.loads((MODELS_DIR / f"{model_name}.json").read_text(encoding="utf-8"))

def combine_per_target(model_name: str, predictions_of: Callable[[str], dict]) -> dict:
    """Each target's predictions from the network chosen for it; a network used for several targets predicts once."""
    choice = per_target_choice(model_name)
    predictions_by_network = {network_name: predictions_of(network_name) for network_name in set(choice.values())}
    return {target: predictions_by_network[network_name][target] for target, network_name in choice.items()}

def available_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_network(model_name: str, device: torch.device) -> tuple[MultiHeadNetwork, dict[str, list[str]]]:
    """Rebuild models/<model_name>.pt with its saved parameters and weights; also return the class names of each head."""
    saved = torch.load(MODELS_DIR / f"{model_name}.pt", map_location=device, weights_only=True)
    class_counts = {target: len(names) for target, names in saved["class_names"].items()}
    network = build_network(saved["model_type"], class_counts, saved["parameters"]).to(device)
    network.load_state_dict(saved["weights"])
    return network, saved["class_names"]

def build_network(model_name: str, class_counts: dict[str, int], parameters: dict) -> MultiHeadNetwork:
    """The network with one head per target in parameters["targets"], or per target of class_counts if absent."""
    targets = parameters.get("targets", tuple(class_counts))
    architecture = {name: value for name, value in parameters.items() if name not in NOT_BUILDER_PARAMETERS}
    return NETWORK_BUILDERS[model_name]({target: class_counts[target] for target in targets}, **architecture)

def train_with_early_stopping(network: MultiHeadNetwork, learning_rate: float, train_data: TrainingData, held_out: TrainingData, augmentation: str = "none") -> list[dict]:
    """Train until the held-out macro F1 (the mean of the network's targets) has not improved for
    EPOCHS_WITHOUT_IMPROVEMENT_LIMIT epochs, and keep the weights of the best epoch. Returns one row per epoch."""
    optimizer = build_optimizer(network, learning_rate)
    history, best_score, best_weights, epochs_without_improvement = [], -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(network, optimizer, train_data, augmentation)
        held_out_f1 = macro_f1_per_target(network, held_out)
        mean_f1 = float(np.mean(list(held_out_f1.values())))
        history.append({"epoch": epoch, "train_loss": train_loss, **held_out_f1, "mean": mean_f1})
        if mean_f1 > best_score:
            best_score, best_weights, epochs_without_improvement = mean_f1, copy.deepcopy(network.state_dict()), 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == EPOCHS_WITHOUT_IMPROVEMENT_LIMIT:
                break
    network.load_state_dict(best_weights)
    return history

def train_for_epochs(network: MultiHeadNetwork, learning_rate: float, train_data: TrainingData, epoch_count: int, augmentation: str = "none") -> None:
    optimizer = build_optimizer(network, learning_rate)
    for epoch in range(1, epoch_count + 1):
        print(f"epoch {epoch:2}: train loss {train_one_epoch(network, optimizer, train_data, augmentation):.3f}")

def build_optimizer(network: MultiHeadNetwork, learning_rate: float) -> torch.optim.Optimizer:
    return torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)

def train_one_epoch(network: MultiHeadNetwork, optimizer: torch.optim.Optimizer, train_data: TrainingData, augmentation: str = "none") -> float:
    """One pass over train in random batches, each one augmented (see augmentation.AUGMENTATIONS); the loss
    is the sum of the losses of the network's heads."""
    network.train()
    loss_function = nn.CrossEntropyLoss(ignore_index=NO_LABEL)
    total_loss = 0.0
    for batch in torch.randperm(len(train_data.pixels), device=train_data.pixels.device).split(BATCH_SIZE):
        batch_labels = {target: codes[batch] for target, codes in train_data.labels.items()}
        pixels, batch_labels = augment_batch(train_data.pixels[batch], batch_labels, augmentation)
        scores = network(to_network_input(pixels))
        loss = sum(loss_function(scores[target], batch_labels[target]) for target in network.targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(batch)
    return total_loss / len(train_data.pixels)

@torch.no_grad()
def predict_probabilities(network: MultiHeadNetwork, pixels: torch.Tensor) -> dict[str, np.ndarray]:
    """The probability of every class for every image, per head (softmax of the head's scores)."""
    network.eval()
    probabilities = {target: [] for target in network.targets}
    for batch in torch.arange(len(pixels), device=pixels.device).split(BATCH_SIZE):
        scores = network(to_network_input(pixels[batch]))
        for target in network.targets:
            probabilities[target].append(torch.softmax(scores[target], dim=1).cpu())
    return {target: torch.cat(batches).numpy() for target, batches in probabilities.items()}

def predict_classes(network: MultiHeadNetwork, pixels: torch.Tensor) -> dict[str, np.ndarray]:
    """The position of the most probable class of every image, per target."""
    return {target: target_probabilities.argmax(axis=1) for target, target_probabilities in predict_probabilities(network, pixels).items()}

def macro_f1_per_target(network: MultiHeadNetwork, data: TrainingData) -> dict[str, float]:
    predictions = predict_classes(network, data.pixels)
    scores = {}
    for target in network.targets:
        labels = data.labels[target].cpu().numpy()
        has_label = labels != NO_LABEL
        scores[target] = float(f1_score(labels[has_label], predictions[target][has_label], average="macro", zero_division=0))
    return scores