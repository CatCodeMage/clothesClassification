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

if __name__ == "__main__":
    train = load_image_split("train")
    print(f"{len(train.ids)} images, pixels {train.pixels.shape} {train.pixels.dtype}, {train.is_grayscale.sum()} grayscale")
    print(train.labels.nunique().to_dict())