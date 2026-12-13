"""Gather every result of the project into dashboard/data.js and copy its plots to dashboard/assets/, so
dashboard/index.html opens with a double click and needs no server. A browser does not let a local page
read JSON files from disk, but it does let it load a local script, so the data is written as JavaScript.

Run it again whenever there are new results: anything still missing shows up as pending in the dashboard.

Usage: python -m dashboard.build_data
"""

from __future__ import annotations

import ast
import json
import pickle
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import DATASET_DIR, IMAGE_FOLDER_OF_SPLIT, MODELS_DIR, TARGET_COLUMNS, jsonable
from image_data import load_image_split, to_training_data
from networks import NETWORK_BUILDERS, NETWORK_MODEL_NAMES, PER_TARGET_NETWORK, available_device, combine_per_target, load_network, macro_f1_per_target, per_target_choice

DASHBOARD_DIR = Path("dashboard")
ASSETS_DIR = DASHBOARD_DIR / "assets"
DATA_FILE = DASHBOARD_DIR / "data.js"
EXPERIMENTS_DIR = Path("experiments")
NETWORK_EXPERIMENTS_DIR = EXPERIMENTS_DIR / "neural_networks"
DATA_AMOUNT_DIR = EXPERIMENTS_DIR / "data_amount"
LEARNING_CURVE_MODELS = ("knn", "mlp")
EDA_PLOTS_DIR = Path("eda_plots")
# Every model the project plans, in a fixed order: each keeps its place and its colour in every chart.
MODEL_ORDER = ("dummy", "knn", "kmeans", "svm", "knn_augmented", "kmeans_augmented", "mlp", "cnn", "mlp_features", "cnn_per_target")
MODEL_DESCRIPTIONS = {
    "dummy": "Always predicts the most frequent class: the baseline.",
    "knn": "k nearest neighbours on the ResNet18 features.",
    "kmeans": "One cluster per class, named after its most common label.",
    "svm": "Support vector machine (RBF kernel) on the ResNet18 features.",
    "knn_augmented": "KNN also trained on augmented copies of train.",
    "kmeans_augmented": "KMeans also trained on augmented copies of train.",
    "mlp": "Fully connected network on the raw pixels, one head per target.",
    "cnn": "ResNet18 fine-tuned on the images, one head per target.",
    "mlp_features": "The MLP's size on the SVM's input: the ResNet18 features instead of the pixels.",
    "cnn_per_target": "The CNN with, for each target, the heads it scored best with: subCategory and articleType alone, colour with all three.",
}
PLOT_KINDS = ("confusion_matrix", "roc", "pr")
SEARCH_ROWS_SHOWN = 12
# Chosen on validation by the mean macro F1 of the three targets (see design_decisions.md).
FINAL_MODEL = "svm"

def build_dashboard_data() -> None:
    if ASSETS_DIR.exists():
        shutil.rmtree(ASSETS_DIR)
    ASSETS_DIR.mkdir(parents=True)
    data = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "targets": list(TARGET_COLUMNS),
        "dataset": dataset_summary(),
        "eda_plots": copy_plots(sorted(EDA_PLOTS_DIR.glob("*.png")), "eda"),
        "models": [model_summary(model_name) for model_name in MODEL_ORDER],
        "final_model": FINAL_MODEL,
        "experiments": experiments_summary(),
    }
    DATA_FILE.write_text("window.DASHBOARD_DATA = " + json.dumps(jsonable(data), indent=1, allow_nan=False) + ";\n", encoding="utf-8")
    print(f"Saved {DATA_FILE} and {sum(1 for _ in ASSETS_DIR.rglob('*.png'))} plots to {ASSETS_DIR}")

def dataset_summary() -> dict:
    """Images per split, and the classes of each target in train with how many images each has."""
    splits = {}
    for split, folder in IMAGE_FOLDER_OF_SPLIT.items():
        styles_file = DATASET_DIR / folder / "styles.csv"
        if styles_file.is_file():
            splits[split] = len(pd.read_csv(styles_file, usecols=["id", "baseColour"]).dropna(subset=["baseColour"]))
    class_counts = {}
    train_styles = DATASET_DIR / IMAGE_FOLDER_OF_SPLIT["train"] / "styles.csv"
    if train_styles.is_file():
        styles = pd.read_csv(train_styles, usecols=list(TARGET_COLUMNS)).dropna(subset=["baseColour"])
        for target in TARGET_COLUMNS:
            counts = styles[target].value_counts()
            class_counts[target] = [{"class": name, "images": int(count)} for name, count in counts.items()]
    return {"images_per_split": splits, "train_class_counts": class_counts}

def model_summary(model_name: str) -> dict:
    """What there is of one model: its validation and test scores, best parameters, plots and searches.
    status is ready, pending (not trained or not evaluated yet) or outdated (made by older code)."""
    is_network = model_name in NETWORK_MODEL_NAMES
    summary = {
        "name": model_name,
        "kind": "network" if is_network else "features",
        "description": MODEL_DESCRIPTIONS[model_name],
        "issues": [],
    }
    model_file = MODELS_DIR / f"{model_name}{saved_model_extension(model_name)}"
    if not model_file.is_file():
        summary.update(status="pending", issues=[f"Not trained yet: {model_file} does not exist."])
        return summary
    if is_network:
        summary.update(network_training_summary(model_name, model_file))
    else:
        summary.update(feature_model_training_summary(model_file))
    summary["test"] = test_summary(model_name, summary["issues"])
    summary["plots"] = model_plots(model_name)
    summary["status"] = "ready" if not summary["issues"] else "outdated"
    return summary

def saved_model_extension(model_name: str) -> str:
    """Feature models are pickles, networks .pt files, and the CNN per target a .json naming a network per target."""
    if model_name == PER_TARGET_NETWORK:
        return ".json"
    return ".pt" if model_name in NETWORK_MODEL_NAMES else ".pkl"

def feature_model_training_summary(model_file: Path) -> dict:
    with model_file.open("rb") as handle:
        bundle = pickle.load(handle)
    issues = []
    if "validation_macro_f1" not in bundle:
        issues.append("Trained by older code that did not save validation macro F1: train it again.")
    model_name = model_file.stem
    return {
        "validation_macro_f1": bundle.get("validation_macro_f1"),
        "best_parameters": {target: short_parameter_names(parameters) for target, parameters in bundle.get("best_parameters", {}).items()},
        "searches": {target: feature_search_rows(model_name, target) for target in TARGET_COLUMNS},
        "issues": issues,
    }

def short_parameter_names(parameters: dict) -> dict:
    """kneighborsclassifier__n_neighbors reads as n_neighbors."""
    return {name.split("__")[-1]: value for name, value in parameters.items()}

def feature_search_rows(model_name: str, target: str) -> list[dict] | None:
    search_file = Path(model_name) / "results" / f"cv_search_{target}.csv"
    if not search_file.is_file():
        return None
    table = pd.read_csv(search_file).head(SEARCH_ROWS_SHOWN)
    return [
        {"parameters": short_parameter_names(ast.literal_eval(row["params"])), "cross_validated_macro_f1": row["mean_test_score"],
         "train_macro_f1": row["mean_train_score"], "spread": row["std_test_score"]}
        for _, row in table.iterrows()
    ]

def network_training_summary(model_name: str, model_file: Path) -> dict:
    if model_name == PER_TARGET_NETWORK:
        return per_target_training_summary(model_name)
    saved = torch.load(model_file, map_location="cpu", weights_only=True)
    results_dir = Path(model_name) / "results"
    search_file, history_file = results_dir / "search.csv", results_dir / "training_history.csv"
    return {
        "validation_macro_f1": network_validation_macro_f1(model_name),
        "best_parameters": {"all targets": saved["parameters"]},
        "network_search": pd.read_csv(search_file).to_dict("records") if search_file.is_file() else None,
        "training_history": pd.read_csv(history_file).to_dict("records") if history_file.is_file() else None,
        "issues": [],
    }

def per_target_training_summary(model_name: str) -> dict:
    """The network of each target stands for its parameters; there is no search or history of its own."""
    return {
        "validation_macro_f1": network_validation_macro_f1(model_name),
        "best_parameters": {target: {"network": network_name} for target, network_name in per_target_choice(model_name).items()},
        "network_search": None,
        "training_history": None,
        "issues": [],
    }

def network_validation_macro_f1(model_name: str) -> dict[str, float]:
    """train_images prints the validation score but does not save it, so it is measured again here."""
    if model_name == PER_TARGET_NETWORK:
        return combine_per_target(model_name, single_network_validation_macro_f1)
    return single_network_validation_macro_f1(model_name)

def single_network_validation_macro_f1(model_name: str) -> dict[str, float]:
    device = available_device()
    network, class_names = load_network(model_name, device)
    validation = to_training_data(load_image_split("validation"), class_names, device)
    return macro_f1_per_target(network, validation)

def test_summary(model_name: str, issues: list[str]) -> dict | None:
    """The test scores of evaluation.py, or None (and an issue) if the model was not evaluated with it."""
    metrics_file = Path(model_name) / "results" / "metrics.json"
    if not metrics_file.is_file():
        issues.append(f"Not evaluated on test yet: run python -m evaluation {model_name}.")
        return None
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))["targets"]
    if any("macro_f1" not in scores for scores in metrics.values()):
        issues.append(f"metrics.json was written by an older evaluation.py: run python -m evaluation {model_name} again.")
        return None
    return {target: target_test_summary(scores) for target, scores in metrics.items()}

def target_test_summary(scores: dict) -> dict:
    report = scores["classification_report"]
    per_class = [
        {"class": name, "precision": values["precision"], "recall": values["recall"], "f1": values["f1-score"], "support": int(values["support"])}
        for name, values in report.items() if isinstance(values, dict) and name not in ("macro avg", "weighted avg")
    ]
    return {
        "accuracy": scores["accuracy"],
        "macro_f1": scores["macro_f1"],
        "weighted_precision": scores["weighted_precision"],
        "weighted_recall": scores["weighted_recall"],
        "weighted_f1": scores["weighted_f1"],
        "mean_auc": mean_or_none(scores.get("roc_auc")),
        "mean_average_precision": mean_or_none(scores.get("average_precision")),
        "per_class": sorted(per_class, key=lambda row: -row["support"]),
    }

def mean_or_none(values_by_class: dict | None) -> float | None:
    return float(np.mean(list(values_by_class.values()))) if values_by_class else None

def model_plots(model_name: str) -> dict:
    """The plots evaluation.py saved, copied next to the dashboard: {target: {kind: path}}."""
    plots = {}
    for target in TARGET_COLUMNS:
        found = [Path(model_name) / "results" / f"{kind}_{target}.png" for kind in PLOT_KINDS]
        copied = copy_plots([path for path in found if path.is_file()], f"models/{model_name}")
        plots[target] = {kind: path for kind in PLOT_KINDS for path in copied if Path(path).name.startswith(f"{kind}_")}
    return plots

def copy_plots(paths: list[Path], folder: str) -> list[str]:
    """Copy the plots into dashboard/assets/<folder> and return their paths relative to the dashboard."""
    destination = ASSETS_DIR / folder
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for path in paths:
        shutil.copy2(path, destination / path.name)
        copied.append(f"assets/{folder}/{path.name}")
    return copied

def experiments_summary() -> dict:
    """Each experiment's rows, or None while it has not been run."""
    return {
        "colour_features": read_rows(EXPERIMENTS_DIR / "compare_colour_features.csv"),
        "mlp_capacity": capacity_summary(NETWORK_EXPERIMENTS_DIR / "mlp_capacity.csv"),
        "augmentation": {model_name: seed_summary(NETWORK_EXPERIMENTS_DIR / f"{model_name}_augmentation.csv", "augmentation") for model_name in NETWORK_BUILDERS},
        "target_sets": {model_name: seed_summary(NETWORK_EXPERIMENTS_DIR / f"{model_name}_target_sets.csv", "target_set") for model_name in NETWORK_BUILDERS},
        "class_size": class_size_summary(),
        "learning_curve": {model_name: learning_curve_summary(DATA_AMOUNT_DIR / f"{model_name}_learning_curve.csv") for model_name in LEARNING_CURVE_MODELS},
    }

def class_size_summary() -> dict | None:
    """The macro F1 of the classes with at least N train images, and the plot of every class's F1."""
    thresholds_file = DATA_AMOUNT_DIR / "class_size_thresholds.csv"
    if not thresholds_file.is_file():
        return None
    plots = copy_plots([path for path in [DATA_AMOUNT_DIR / "class_size.png"] if path.is_file()], "experiments")
    return {"thresholds": pd.read_csv(thresholds_file).to_dict("records"), "plot": plots[0] if plots else None}

def learning_curve_summary(path: Path) -> dict | None:
    """Mean and spread over the seeds of each class group's macro F1, per target and number of train images."""
    if not path.is_file():
        return None
    runs = pd.read_csv(path)
    groups = [column for column in runs.columns if column not in ("target", "seed", "train_share", "train_images")]
    grouped = runs.groupby(["target", "train_images"])[groups].agg(["mean", "std"])
    grouped.columns = ["_".join(column) for column in grouped.columns]
    rows = grouped.reset_index().to_dict("records")
    return {"seeds": int(runs["seed"].nunique()), "groups": groups, "rows": [{key: (None if pd.isna(value) else value) for key, value in row.items()} for row in rows]}

def read_rows(path: Path) -> list[dict] | None:
    return pd.read_csv(path).to_dict("records") if path.is_file() else None

def capacity_summary(path: Path) -> dict | None:
    """One row per size: mean and spread of its seeds. A sweep with one run per size has no spread."""
    if not path.is_file():
        return None
    runs = pd.read_csv(path)
    seed_count = runs["seed"].nunique() if "seed" in runs else 1
    grouped = runs.groupby(["weights", "hidden_units"], sort=True)[["train_macro_f1", "held_out_macro_f1"]].agg(["mean", "std"]).reset_index()
    grouped.columns = ["_".join(column).strip("_") for column in grouped.columns]
    return {"seeds": seed_count, "rows": grouped.fillna(0).to_dict("records")}

def seed_summary(path: Path, group_column: str) -> dict | None:
    """Mean and spread over the seeds of every score column, one row per value of group_column."""
    if not path.is_file():
        return None
    runs = pd.read_csv(path)
    score_columns = [column for column in runs.columns if column not in (group_column, "seed", "best_epoch")]
    grouped = runs.groupby(group_column, sort=False)[score_columns].agg(["mean", "std"])
    grouped.columns = ["_".join(column) for column in grouped.columns]
    rows = grouped.reset_index().to_dict("records")
    return {"seeds": int(runs["seed"].nunique()), "rows": [{key: (None if pd.isna(value) else value) for key, value in row.items()} for row in rows]}

if __name__ == "__main__":
    build_dashboard_data()
