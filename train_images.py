"""Train a neural network directly on the images: one network with a head per target.

Usage: python -m train_images mlp
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image

from common import DATASET_DIR, IMAGE_FOLDER_OF_SPLIT, TARGET_COLUMNS

IMAGE_SIZE = (60, 80)
NO_LABEL = -100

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

if __name__ == "__main__":
    train = load_image_split("train")
    class_names = class_names_per_target(train)
    train_labels = encode_labels(train, class_names)
    for target in TARGET_COLUMNS:
        print(f"{target}: {len(class_names[target])} classes, first image is {train_labels[target][0]} = {train.labels[target][0]}, "
              f"{(train_labels[target] == NO_LABEL).sum()} images without label")