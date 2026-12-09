"""Exploratory data analysis of the three targets in the training split: missing values and class balance.

Usage: kaggle_env/Scripts/python.exe -m eda
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import TARGET_COLUMNS

TRAIN_STYLES = Path("dataset/train/styles.csv")
RARE_CLASS_LIMIT = 50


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


if __name__ == "__main__":
    targets = pd.read_csv(TRAIN_STYLES, usecols=TARGET_COLUMNS)
    print_missing_values(targets)
    print_target_balance(targets)