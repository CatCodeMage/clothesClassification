# Clothes classification
Fashion Product Images (Small) is a Kaggle dataset of about 44,000 color product photos from an Indian fashion e-commerce site. Each image comes with a row in styles.csv holding catalogue attributes such as gender, category, article type, color, season and usage. This project uses the images to predict three attributes of each product, comparing classical models on pretrained features against neural networks trained on the images.

Dataset: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small

Authors: Andreu Elías Puigvert Gómez (NIU 1709201) and Biel Constenla Gutiérrez (NIU 1703231).

## Results
Models are chosen on validation by macro F1, the mean of every class's F1, because the classes are very unbalanced; test is used once, to report. The final model is the **SVM** (RBF kernel on the ResNet18 features), with the best mean validation macro F1 of the three targets: 0.592, against 0.587 for the CNN per target, a tie in practice.

| Model (test) | subCategory macro F1 | articleType macro F1 | baseColour macro F1 | Accuracy (sub / art / colour) |
|---|---|---|---|---|
| **SVM (final)** | **0.774** | **0.637** | **0.352** | 0.958 / 0.864 / 0.667 |
| CNN per target | 0.767 | 0.661 | 0.370 | 0.968 / 0.884 / 0.701 |
| CNN | 0.767 | 0.643 | 0.370 | 0.967 / 0.887 / 0.701 |
| MLP on the features | 0.759 | 0.620 | 0.335 | 0.948 / 0.849 / 0.637 |
| KNN | 0.748 | 0.603 | 0.257 | 0.935 / 0.819 / 0.506 |
| MLP on the pixels | 0.632 | 0.483 | 0.270 | 0.917 / 0.786 / 0.608 |
| KMeans | 0.336 | 0.238 | 0.048 | 0.838 / 0.690 / 0.296 |
| Dummy (most frequent class) | 0.013 | 0.002 | 0.008 | 0.346 / 0.159 / 0.226 |

What the experiments show:
- **Accuracy is high, but a group of classes fails, and they are the ones with few images.** With the SVM on validation, 24 of the 132 articleType classes score below 0.3 F1, and 23 of them have fewer than 50 train images. Keeping only the classes with at least 100 train images, its macro F1 rises to 0.93 on subCategory and 0.83 on articleType. The learning curves of KNN and the MLP are still rising with the whole of train: more data would help.
- **Colour is the exception.** It also fails on common colours, because close shades (Grey, Brown, Navy Blue) are taken for Black: it needs more than data, such as grouping close shades or checking doubtful labels.
- **In the CNN, the colour head hurts the shape targets** (0.04 to 0.05 held-out macro F1, three seeds), so the CNN per target trains subCategory and articleType apart. It gains on articleType's rare classes but does not beat the SVM.
- **The SVM's lead comes from its input and its classifier.** The MLP on the ResNet18 features is far better than the MLP on the pixels, but still behind the SVM on the same features.
- **Low risk:** the system classifies clothes, not people; an error is a mislabelled product in a catalogue.

The full analysis is in the report, [report/informe.pdf](report/informe.pdf) (in Spanish), and the slides in [report/presentacion.pdf](report/presentacion.pdf). Every decision, with its numbers, is in [design_decisions.md](design_decisions.md); the figures of the report are in `report/figures/`.

## Installation
With the virtual environment active, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

On Windows, this installs PyTorch **without GPU support**, because that is the default build on PyPI. With an NVIDIA GPU, install the CUDA build first and then run the command above:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

To check that PyTorch sees the GPU (it should print `True`):

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## Targets
The models predict three columns of styles.csv:

| Column | What it is | Classes |
|---|---|---|
| `subCategory` | Product group, such as Topwear, Shoes or Watches | 45 |
| `articleType` | Specific product, such as Tshirts, Casual Shoes or Handbags | 143 |
| `baseColour` | Main colour of the product | 46 |

The 15 products without `baseColour` are dropped. The reasons behind this and the other design choices are in [design_decisions.md](design_decisions.md).

## Data split
`splitData.py` copies the images into `dataset/train` (70%), `dataset/validate` (20%) and `dataset/test` (10%). Each folder gets its own `styles.csv`. The split is stratified by `articleType`, which almost always determines `subCategory`, so both keep the same class proportions in every folder. It uses a fixed seed, so running it again gives the same split.

## Running the project
[run_project.ipynb](run_project.ipynb) runs every step in order, one command per cell, with what each one does and what it writes. The same commands can be run from a terminal at the project root. Jupyter is not in `requirements.txt`; to open the notebook, add it to the virtual environment:

```powershell
python -m pip install notebook
```

## Code info

- Scripts are run as modules from the project root (`python -m train_features knn`), so they can import the shared modules.
- The models are `dummy`, `knn`, `svm`, `kmeans` and `mlp_features` (on ResNet18 features), `knn_augmented` and `kmeans_augmented` (the same, also trained on augmented copies of train), the networks `mlp` and `cnn` (on the images), and `cnn_per_target` (a CNN per set of targets, see below). Each model folder only keeps its `results`.

### Data
- `splitData.py` makes the train, validation and test folders described above from `dataset/images` and `dataset/styles.csv`.
- `eda.py` analyses the three targets in train (missing values, class balance) and saves its plots to `eda_plots/`.

### Features
- `batch_extractor.py` extracts the 512 ResNet18 features of every image (`feature_extractor.py`) and saves `features/<split>.npz`.
- `colour_features.py` builds `features/colour_<split>.npz` (ResNet18 features plus a colour histogram, no grayscale images); baseColour is trained and evaluated on it.
- `augmented_features.py` extracts the same features from augmented copies of train (mirrored, turned a little, some in gray) and saves `features/train_augmented.npz` and `features/colour_train_augmented.npz`.

### Training
- `train_features.py` trains a model on the features, one estimator per target, searching its hyperparameters with cross-validation on train, and saves it to `models/<model>.pkl` with its validation macro F1. With `--augmented` (KNN and KMeans only) train also gets the augmented rows and the model is saved as `<model>_augmented.pkl`.
- `train_images.py` trains a network on the images, one network with a head per target: it searches the hyperparameters on part of train, retrains the best on the whole of train and saves `models/<model>.pt` and `<model>/results/search.csv`. It also trains the CNN with only some heads (`cnn_shape`, `cnn_subCategory`, `cnn_articleType`, `cnn_baseColour`) with the CNN's best parameters.
- `train_cnn_per_target.py` builds `cnn_per_target`: each target keeps the heads it scored best with in the target-set experiment (mean of its seeds), the networks that choice needs are trained, and the choice is saved to `models/cnn_per_target.json`.
- `image_data.py` loads the images as the networks read them, `networks.py` builds (MLP, CNN) and trains them, and `augmentation.py` holds the data augmentation shared by the networks and `augmented_features.py`.
- `common.py` holds what every feature model shares: loading the feature archives, loading `models/<model>.pkl` and predicting one target.

### Experiments
Each script in `experiments/` answers one design question on train alone and writes its CSV and plot next to itself:
- `compare_colour_features.py`: which colour features help baseColour.
- `neural_networks/mlp_capacity.py`: how big the MLP should be (train against held-out macro F1 for growing widths).
- `neural_networks/augmentation_variants.py`: whether data augmentation helps a network.
- `neural_networks/target_sets.py`: whether one network for the three targets beats networks for some of them.
- `data_amount/class_size.py`: whether the classes with few train images are the ones that fail (validation F1 of every class against its train images, for any trained models).
- `data_amount/learning_curve.py`: whether more data would help (KNN or a network trained on 10%, 25%, 50% and 100% of train).

### Report and runs on the GPU computer
- `report/make_figures.py` builds every figure of the report into `report/figures/` (`python -m report.make_figures`).
- `run_remaining.sh` runs, on the computer with the GPU, the last training and experiment steps and zips their results.
- `logs/` keeps the output of those runs, as evidence of how each result was obtained: one `<step>.log` per step (the search scores, the epochs and the validation macro F1 it printed), and `run_all.txt` and `run_all_local.txt` with the start and end time of every step.
- `docs/planning.md` is the first plan of the project, with what was actually done next to it.

### Evaluation and inference
- `evaluation.py` evaluates any trained model on test and writes `metrics.json` (accuracy, macro F1, weighted precision, recall and F1, the per-class report), the confusion matrices, and the ROC and precision-recall curves to `<model>/results`:

```powershell
python -m evaluation knn
```

- `infer.py` predicts the three targets of one image with any trained model. Without an image path it uses `dataset/test/images/16988.jpg`:

```powershell
python -m infer knn dataset/test/images/16988.jpg
```

## Results dashboard (made entirely by AI)
`dashboard/index.html` shows every result of the project in one page: the models compared on validation and test, each model's plots and per-class scores, the experiments, the data, the final model, and in red anything still missing. It needs no server: open the file in a browser. After new results, refresh its data from the project root:

```powershell
python -m dashboard.build_data
```

This writes `dashboard/data.js` and copies the plots to `dashboard/assets/`; a browser does not let a local page read JSON or CSV files, but it does load a local script.

**The dashboard is not part of our own work.** We had its four files (`index.html`, `style.css`, `app.js`, `build_data.py`) designed and written entirely by AI (Claude, by Anthropic), including what it shows and how. We only looked over it briefly and made no decisions about it. Our work is the models, the experiments and their analysis.
