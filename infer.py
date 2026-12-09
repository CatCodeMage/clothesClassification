"""Predict the three targets of one image with a trained model.

Usage: python -m infer knn [image_path]
"""

from __future__ import annotations

import argparse
from pathlib import Path

from common import MODEL_NAMES, TARGET_COLUMNS, load_model, predict_target
from feature_extractor import extract_single_feature

DEFAULT_IMAGE = Path("dataset/test/images/16988.jpg")


def predict_image(model_name: str, image_path: str | Path) -> dict[str, str]:
    features = extract_single_feature(image_path).reshape(1, -1)
    bundle = load_model(model_name, features.shape[1])
    return {target: str(predict_target(bundle, target, features)[0]) for target in TARGET_COLUMNS}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict the three targets of one image with a trained model.")
    parser.add_argument("model", choices=MODEL_NAMES)
    parser.add_argument("image", nargs="?", default=DEFAULT_IMAGE, type=Path)
    arguments = parser.parse_args()
    print(predict_image(arguments.model, arguments.image))