"""The images as the neural networks read them: RGB pixels of one size, with their labels as class positions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from PIL import Image

from common import DATASET_DIR, IMAGE_FOLDER_OF_SPLIT, TARGET_COLUMNS
from feature_extractor import IMAGENET_MEAN, IMAGENET_STD

IMAGE_SIZE = (60, 80)
NO_LABEL = -100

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
            pixels.append(image_pixels(image))
    return ImageSplit(styles["id"].to_numpy(), np.stack(pixels), np.array(is_grayscale), styles[list(TARGET_COLUMNS)].reset_index(drop=True))

def image_pixels(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB").resize(IMAGE_SIZE))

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

def to_network_input(pixels: torch.Tensor) -> torch.Tensor:
    """uint8 images as (image, height, width, channel) to floats as (image, channel, height, width), the
    layout PyTorch expects, normalised with the ImageNet mean and spread the CNN was pretrained with."""
    images = pixels.permute(0, 3, 1, 2).float() / 255
    mean = torch.tensor(IMAGENET_MEAN, device=pixels.device).view(1, 3, 1, 1)
    spread = torch.tensor(IMAGENET_STD, device=pixels.device).view(1, 3, 1, 1)
    return (images - mean) / spread