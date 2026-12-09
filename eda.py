"""Exploratory data analysis of the three targets in the training split: missing values and class balance.

Usage: kaggle_env/Scripts/python.exe -m eda
"""

from __future__ import annotations

from collections import Counter

from itertools import combinations

from pathlib import Path

import pandas as pd

from PIL import Image

from scipy.stats.contingency import association

from common import TARGET_COLUMNS

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TRAIN_STYLES = Path("dataset/train/styles.csv")
RARE_CLASS_LIMIT = 50
PLOTS_DIR = Path("eda_plots")
BAR_COLOR = "#2a6f97"

TRAIN_IMAGES_DIR = Path("dataset/train/images")
EXAMPLE_ROWS = 3
EXAMPLE_COLUMNS = 6
RANDOM_STATE = 42

def print_missing_values(targets: pd.DataFrame) -> None:
    print(f"{len(targets)} products in train. \n\nMissing values per target:")
    print(f"{targets.isna().sum().to_string()}\n")


def print_target_balance(targets: pd.DataFrame) -> None:
    for target in TARGET_COLUMNS:
        counts = targets[target].value_counts()
        rare_classes = counts[counts < RARE_CLASS_LIMIT]
        print(f"{target}: {len(counts)} classes")
        print(f"  most frequent: {counts.index[0]} ({counts.iloc[0] / len(targets):.1%} of train)")
        print(f"  largest / smallest class: {counts.iloc[0]} / {counts.iloc[-1]} images")
        print(f"  classes with fewer than {RARE_CLASS_LIMIT} images: {len(rare_classes)}")
    print()

def save_class_distribution(targets: pd.DataFrame, target: str) -> None:
    """One bar per class, largest first. The count axis is logarithmic so the smallest classes stay visible."""
    counts = targets[target].value_counts()
    figure, axis = plt.subplots(figsize=(max(8, len(counts) * 0.12), 5))
    axis.bar(range(len(counts)), counts.values, color=BAR_COLOR)
    axis.axhline(RARE_CLASS_LIMIT, color="black", linestyle="--", linewidth=1, label=f"{RARE_CLASS_LIMIT} images")
    axis.set_yscale("log")
    axis.set_xticks(range(len(counts)), counts.index, rotation=90, fontsize=6)
    axis.set(title=f"{target}: images per class in train", ylabel="Images (log scale)")
    axis.legend(loc="upper right")
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    figure.savefig(PLOTS_DIR / f"class_distribution_{target}.png", dpi=150)
    plt.close(figure)

def print_image_formats(ids: pd.Series) -> None:
    """Size and colour mode of every train image: the models expect one fixed format."""
    formats = Counter()
    for image_id in ids:
        with Image.open(TRAIN_IMAGES_DIR / f"{image_id}.jpg") as image:
            formats[(image.size, image.mode)] += 1
    print("Image formats (width x height, colour mode):")
    for (size, mode), count in formats.most_common():
        print(f"  {size[0]}x{size[1]} {mode}: {count} images")
    print()

def save_example_images(styles: pd.DataFrame) -> None:
    """A random sample of train images with their three labels, to show what the models see."""
    examples = styles.dropna().sample(EXAMPLE_ROWS * EXAMPLE_COLUMNS, random_state=RANDOM_STATE)
    figure, axes = plt.subplots(EXAMPLE_ROWS, EXAMPLE_COLUMNS, figsize=(EXAMPLE_COLUMNS * 2, EXAMPLE_ROWS * 3))
    for axis, example in zip(axes.flat, examples.itertuples()):
        axis.imshow(Image.open(TRAIN_IMAGES_DIR / f"{example.id}.jpg"), cmap="gray")
        axis.set_title(f"{example.subCategory}\n{example.articleType}\n{example.baseColour}", fontsize=8)
        axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(PLOTS_DIR / "example_images.png", dpi=150)
    plt.close(figure)

def print_target_associations(targets: pd.DataFrame) -> None:
    """Cramer's V between each pair of targets: 0 means unrelated, 1 means one target fixes the other."""
    labelled = targets.dropna()
    print("Association between targets (Cramer's V):")
    for first, second in combinations(TARGET_COLUMNS, 2):
        strength = association(pd.crosstab(labelled[first], labelled[second]), method="cramer")
        print(f"  {first} - {second}: {strength:.2f}")
    print()

def print_article_types_in_several_subcategories(targets: pd.DataFrame) -> None:
    subcategories_per_type = targets.groupby("articleType")["subCategory"].nunique()
    shared_types = subcategories_per_type[subcategories_per_type > 1]
    print(f"articleTypes that appear under more than one subCategory: {len(shared_types)}")
    print(f"  {', '.join(shared_types.index)}")
    print()

if __name__ == "__main__":
    styles = pd.read_csv(TRAIN_STYLES, usecols=["id", *TARGET_COLUMNS])
    targets = styles[list(TARGET_COLUMNS)]
    print_missing_values(targets)
    print_target_balance(targets)
    print_target_associations(targets)
    print_article_types_in_several_subcategories(targets)
    print_image_formats(styles["id"])

    PLOTS_DIR.mkdir(exist_ok=True)
    for target in TARGET_COLUMNS:
        save_class_distribution(targets, target)
    
    save_example_images(styles)
    print(f"Saved the class distribution plots and the example images to {PLOTS_DIR}")