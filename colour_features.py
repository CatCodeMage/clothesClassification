"""Colour histograms of the product photos, used as features for baseColour.

Run as a script, it builds features/colour_<split>.npz: the ResNet18 features of each RGB image
followed by its colour histogram. Grayscale images are left out, because their colour cannot be seen.

Usage: python -m colour_features
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from common import features_for, labels_for, load_archive

FEATURES_DIR = Path("features")
DATASET_DIR = Path("dataset")
IMAGE_FOLDER_OF_SPLIT = {"train": "train", "validation": "validate", "test": "test"}
COLOUR_SPACE = "RGB"
COLOUR_BINS = (8, 8, 8)
BACKGROUND = "keep"
WHITE_BACKGROUND_LIMIT = 230
BORDER_COLOUR_DISTANCE = 30
MIN_PRODUCT_SHARE = 0.02


def colour_histogram(rgb_image: np.ndarray, colour_space: str, bins: tuple[int, int, int], background: str) -> np.ndarray:
    """Share of the product's pixels that falls in each colour bin, in "RGB" or "HSV" space.

    background says which pixels are left out as background: "keep" leaves none, "white" the
    near-white ones, "border" the ones close to the typical colour of the image's border."""
    pixels = np.asarray(Image.fromarray(rgb_image).convert(colour_space)).reshape(-1, 3)
    if background != "keep":
        pixels = pixels[product_pixel_mask(rgb_image, background)]
    histogram, _ = np.histogramdd(pixels, bins=bins, range=[(0, 256)] * 3)
    return histogram.ravel() / histogram.sum()


def product_pixel_mask(rgb_image: np.ndarray, background: str) -> np.ndarray:
    """True for the pixels of the product. If that leaves almost nothing (a product the same colour
    as the background), every pixel is kept."""
    is_product = ~background_pixel_mask(rgb_image, background)
    if is_product.mean() < MIN_PRODUCT_SHARE:
        return np.ones(len(is_product), dtype=bool)
    return is_product


def background_pixel_mask(rgb_image: np.ndarray, background: str) -> np.ndarray:
    rgb_pixels = rgb_image.reshape(-1, 3).astype(int)
    if background == "white":
        return (rgb_pixels >= WHITE_BACKGROUND_LIMIT).all(axis=1)
    border_colour = np.median(border_pixels(rgb_image), axis=0)
    return np.linalg.norm(rgb_pixels - border_colour, axis=1) <= BORDER_COLOUR_DISTANCE


def border_pixels(rgb_image: np.ndarray) -> np.ndarray:
    """The pixels of the outer frame of the image, where the background usually is."""
    return np.concatenate([rgb_image[0], rgb_image[-1], rgb_image[:, 0], rgb_image[:, -1]])


def colour_model_input(rgb_image: np.ndarray, resnet_features: np.ndarray) -> np.ndarray:
    """What every baseColour model reads: the ResNet18 features followed by the colour histogram."""
    return np.concatenate([resnet_features, colour_histogram(rgb_image, COLOUR_SPACE, COLOUR_BINS, BACKGROUND)])


def build_colour_archive(split: str) -> None:
    archive = load_archive(FEATURES_DIR / f"{split}.npz")
    resnet_features = features_for(archive)
    images_dir = DATASET_DIR / IMAGE_FOLDER_OF_SPLIT[split] / "images"
    kept_rows, colour_inputs = [], []
    for row, product_id in enumerate(archive["id"]):
        with Image.open(images_dir / f"{product_id}.jpg") as image:
            if image.mode != "RGB":
                continue
            colour_inputs.append(colour_model_input(np.asarray(image), resnet_features[row]))
            kept_rows.append(row)
    path = FEATURES_DIR / f"colour_{split}.npz"
    np.savez_compressed(
        path,
        id=archive["id"][kept_rows],
        target_baseColour=labels_for(archive, "baseColour")[kept_rows],
        features=np.array(colour_inputs, dtype=np.float32),
    )
    print(f"{split}: kept {len(kept_rows)} of {len(archive['id'])} images, {len(colour_inputs[0])} features each, saved to {path}")


if __name__ == "__main__":
    for split in IMAGE_FOLDER_OF_SPLIT:
        build_colour_archive(split)