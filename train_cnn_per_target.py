"""The CNN as one network per target set: for each target, keep the heads it scored best with in the
target-set experiment, train the networks that choice needs on the whole of train, and save the choice
to models/cnn_per_target.json.

The choice is made on the experiment's held-out part of train, by the mean over its seeds, so validation
and test stay untouched: validation then compares cnn_per_target with the other models, as for any model.
The network with every head is the existing models/cnn.pt; the others are trained here with the CNN's
best search parameters (train_images.py).

Usage: python -m train_cnn_per_target
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from common import MODELS_DIR, TARGET_COLUMNS
from networks import ALL_TARGETS_SET, PER_TARGET_NETWORK, TARGET_SETS, network_name_for
from train_images import train_image_model

BUILDER_NAME = "cnn"
TARGET_SETS_FILE = Path("experiments/neural_networks/cnn_target_sets.csv")
RESULTS_DIR = Path(PER_TARGET_NETWORK) / "results"

def choose_target_sets(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per target: the target set with the highest mean held-out macro F1 over the seeds, its
    spread, and the network with every head for comparison."""
    rows = []
    for target in TARGET_COLUMNS:
        scores = runs.dropna(subset=[target]).groupby("target_set")[target].agg(["mean", "std", "count"])
        chosen_set = scores["mean"].idxmax()
        rows.append({
            "target": target,
            "chosen_set": chosen_set,
            "network": network_name_for(BUILDER_NAME, chosen_set),
            "mean": scores.at[chosen_set, "mean"],
            "std": scores.at[chosen_set, "std"],
            "seeds": int(scores.at[chosen_set, "count"]),
            "mean_with_every_head": scores.at[ALL_TARGETS_SET, "mean"],
            "gain_over_every_head": scores.at[chosen_set, "mean"] - scores.at[ALL_TARGETS_SET, "mean"],
            **{f"mean {set_name}": scores.at[set_name, "mean"] for set_name in TARGET_SETS if set_name in scores.index},
        })
    return pd.DataFrame(rows)

def train_cnn_per_target() -> None:
    choice = choose_target_sets(pd.read_csv(TARGET_SETS_FILE))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    choice.to_csv(RESULTS_DIR / "choice.csv", index=False)
    print(choice[["target", "chosen_set", "mean", "std", "seeds", "mean_with_every_head", "gain_over_every_head"]].round(3).to_string(index=False))

    for network_name in choice["network"].unique():
        if network_name == BUILDER_NAME:
            print(f"{network_name} is the existing models/{network_name}.pt")
            continue
        train_image_model(network_name)

    network_per_target = dict(zip(choice["target"], choice["network"]))
    (MODELS_DIR / f"{PER_TARGET_NETWORK}.json").write_text(json.dumps(network_per_target, indent=2), encoding="utf-8")
    print(f"Saved the network of each target to {MODELS_DIR / f'{PER_TARGET_NETWORK}.json'}: {network_per_target}")

if __name__ == "__main__":
    train_cnn_per_target()
