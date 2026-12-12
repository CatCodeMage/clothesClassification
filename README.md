# Clothes classification
Fashion Product Images (Small) is a Kaggle dataset of about 44,000 color product photos from an Indian fashion e-commerce site. Each image comes with a row in styles.csv holding catalogue attributes such as gender, category, article type, color, season and usage. This project uses the images to predict three attributes of each product, comparing classical models on pretrained features against neural networks trained on the images.

Dataset: https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small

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
- The models are `dummy`, `knn`, `svm` and `kmeans` (on ResNet18 features), `knn_augmented` and `kmeans_augmented` (the same, also trained on augmented copies of train), and the networks `mlp` and `cnn` (on the images). Each model folder only keeps its `results`.

### Data
- `splitData.py` makes the train, validation and test folders described above from `dataset/images` and `dataset/styles.csv`.
- `eda.py` analyses the three targets in train (missing values, class balance) and saves its plots to `eda_plots/`.

### Features
- `batch_extractor.py` extracts the 512 ResNet18 features of every image (`feature_extractor.py`) and saves `features/<split>.npz`.
- `colour_features.py` builds `features/colour_<split>.npz` (ResNet18 features plus a colour histogram, no grayscale images); baseColour is trained and evaluated on it.
- `augmented_features.py` extracts the same features from augmented copies of train (mirrored, turned a little, some in gray) and saves `features/train_augmented.npz` and `features/colour_train_augmented.npz`.

### Training
- `train_features.py` trains a model on the features, one estimator per target, searching its hyperparameters with cross-validation on train, and saves it to `models/<model>.pkl` with its validation macro F1. With `--augmented` (KNN and KMeans only) train also gets the augmented rows and the model is saved as `<model>_augmented.pkl`.
- `train_images.py` trains a network on the images, one network with a head per target: it searches the hyperparameters on part of train, retrains the best on the whole of train and saves `models/<model>.pt` and `<model>/results/search.csv`.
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
`dashboard/index.html` shows every result of the project in one page: the models compared on validation and test, each model's plots and per-class scores, the experiments, the data, and in red what is still missing. It needs no server: open the file in a browser. After new results, refresh its data from the project root:

```powershell
python -m dashboard.build_data
```

This writes `dashboard/data.js` and copies the plots to `dashboard/assets/`; a browser does not let a local page read JSON or CSV files, but it does load a local script.

**The dashboard is not part of the project's own work.** Its four files (`index.html`, `style.css`, `app.js`, `build_data.py`) were designed and written entirely by Claude (Anthropic), including what it shows and how. The student only looked over it briefly and made no decisions about it. The work of the project is the models, the experiments and their analysis.
