"""Feature archives of augmented copies of the training images, for the feature models that learn from
them (KNN and KMeans). ResNet18 is not retrained: the same fixed extractor reads mirrored, turned and
partly gray copies of train, made with the networks' augmentation. Validation and test are not touched.

Writes features/train_augmented.npz (subCategory and articleType) and features/colour_train_augmented.npz
(baseColour, only the copies that kept their colour).

Usage: python -m augmented_features
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from augmentation import augment_batch
from colour_features import colour_model_input
from common import features_path
from feature_extractor import ResNet18FeatureExtractor
from image_data import NO_LABEL, ImageSplit, class_names_per_target, load_image_split, to_training_data
from networks import available_device

AUGMENTED_COPIES = 2
AUGMENTATION = "geometric_and_grayscale"
EXTRACTION_BATCH_SIZE = 256
RANDOM_STATE = 42
SHAPE_TARGETS = ("subCategory", "articleType")

def build_augmented_archives() -> None:
    device = available_device()
    torch.manual_seed(RANDOM_STATE)
    train = load_image_split("train")
    class_names = class_names_per_target(train)
    extractor = ResNet18FeatureExtractor(device=device.type)
    shape_parts = {"id": [], "features": [], **{f"target_{target}": [] for target in SHAPE_TARGETS}}
    colour_parts = {"id": [], "features": [], "target_baseColour": []}
    for copy_number in range(1, AUGMENTED_COPIES + 1):
        for rows in torch.arange(len(train.ids)).split(EXTRACTION_BATCH_SIZE):
            add_augmented_batch(train, rows.numpy(), class_names, extractor, device, shape_parts, colour_parts)
        print(f"Copy {copy_number} of {AUGMENTED_COPIES} extracted")
    save_archive(shape_parts, features_path("train_augmented", "subCategory"))
    save_archive(colour_parts, features_path("train_augmented", "baseColour"))

def add_augmented_batch(train: ImageSplit, rows: np.ndarray, class_names: dict[str, list[str]], extractor: ResNet18FeatureExtractor, device: torch.device, shape_parts: dict, colour_parts: dict) -> None:
    """Augment one batch of train, extract its ResNet18 features, and add its rows to both archives.
    A copy keeps its colour label only if the image was in colour and was not turned gray."""
    batch = ImageSplit(train.ids[rows], train.pixels[rows], train.is_grayscale[rows], train.labels.iloc[rows].reset_index(drop=True))
    batch_data = to_training_data(batch, class_names, device)
    pixels, labels = augment_batch(batch_data.pixels, batch_data.labels, AUGMENTATION)
    rgb_images = pixels.cpu().numpy()
    resnet_features = extractor.extract_batch([Image.fromarray(image) for image in rgb_images])
    shape_parts["id"].append(batch.ids)
    shape_parts["features"].append(resnet_features)
    for target in SHAPE_TARGETS:
        shape_parts[f"target_{target}"].append(batch.labels[target].to_numpy().astype(str))
    has_colour_label = labels["baseColour"].cpu().numpy() != NO_LABEL
    colour_parts["id"].append(batch.ids[has_colour_label])
    colour_parts["features"].append(np.array(
        [colour_model_input(image, features) for image, features in zip(rgb_images[has_colour_label], resnet_features[has_colour_label])],
        dtype=np.float32,
    ))
    colour_parts["target_baseColour"].append(batch.labels["baseColour"].to_numpy().astype(str)[has_colour_label])

def save_archive(parts: dict[str, list[np.ndarray]], path) -> None:
    arrays = {name: np.concatenate(chunks) for name, chunks in parts.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    print(f"Saved {len(arrays['id'])} rows of {arrays['features'].shape[1]} features to {path}")

if __name__ == "__main__":
    build_augmented_archives()