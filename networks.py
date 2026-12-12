"""The neural networks (a shared body with one head per target) and how they are trained and used to predict."""

from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from common import TARGET_COLUMNS
from image_data import IMAGE_SIZE, NO_LABEL, TrainingData, to_network_input


PIXELS_PER_IMAGE = IMAGE_SIZE[0] * IMAGE_SIZE[1] * 3
BATCH_SIZE = 256
MAX_EPOCHS = 100
EPOCHS_WITHOUT_IMPROVEMENT_LIMIT = 5
WEIGHT_DECAY = 0.01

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

def build_network(model_name: str, class_counts: dict[str, int], parameters: dict) -> MultiHeadNetwork:
    architecture = {name: value for name, value in parameters.items() if name != "learning_rate"}
    return NETWORK_BUILDERS[model_name](class_counts, **architecture)

def train_with_early_stopping(network: MultiHeadNetwork, learning_rate: float, train_data: TrainingData, held_out: TrainingData) -> list[dict]:
    """Train until the held-out macro F1 (the mean of the three targets) has not improved for
    EPOCHS_WITHOUT_IMPROVEMENT_LIMIT epochs, and keep the weights of the best epoch. Returns one row per epoch."""
    optimizer = build_optimizer(network, learning_rate)
    history, best_score, best_weights, epochs_without_improvement = [], -1.0, None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss = train_one_epoch(network, optimizer, train_data)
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