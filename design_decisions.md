# Design decisions

Each decision says what was chosen and why, so it does not have to be discussed again.

## Data

- **Targets: `subCategory`, `articleType` and `baseColour`.** They describe what the product is and what it looks like, and all three can be read from the photo. The other columns of styles.csv (season, year, usage, product name) are not visible in the image, so they are not predicted and not used as inputs.
- **Split: 70% train, 20% validation, 10% test, stratified by `articleType`.** `articleType` almost always fixes `subCategory`, so stratifying by it keeps the class proportions of both in every split. The seed is fixed, so the split is reproducible.
- **Rows whose `baseColour` is missing are invalid and are dropped from every split.** There are 13 in train, 2 in validation and none in test. A missing colour is not a real colour: kept as an `"Unknown"` class, the models would learn to predict "Unknown" from images that do have a colour, and at evaluation those rows have no true label to compare with. Dropping 15 of about 40,000 rows loses nothing. With them gone, `baseColour` has 46 classes. They are dropped in `batch_extractor.prepare_dataframe`, so they are not in the feature archives and no model trains or is evaluated on them.
- **Grayscale images are left out of everything about `baseColour`, but kept for `subCategory` and `articleType`.** The EDA found 298 of them in train (out of 31,108; the rest are RGB). A gray photo still shows the shape of the product, but its colour cannot be seen, so its colour label would teach the model something impossible and would count as an unfair error at evaluation. They are left out of `features/colour_<split>.npz`, the input of every `baseColour` model.
- **The EDA only looks at the training split, and only at the three target columns.** Looking at validation or test would mean drawing conclusions from data kept aside for choosing and checking the final model. The other columns are not used by any model, so describing them adds nothing.

## Features

- **Feature extractor: torchvision ResNet18 (BSD-3, ImageNet weights) with the last layer removed, giving 512 features per image.** It is small, fast on the GPU and gives the classical models a compact description of each image. Images are padded to 224x224 with white instead of cropped, so no part of the product is lost; the photos already have a white background.
- **The same 512 features feed one classifier per target.** The vector describes the whole image and each classifier learns which part of it matters for its target. Because ResNet18 was trained to recognise objects, its features capture shape well and colour poorly, which is why `baseColour` is the hardest target for the feature-based models.
- **`baseColour` models read the ResNet18 features followed by an RGB colour histogram of the whole image (8 x 8 x 8 bins, 1,024 numbers in all), with no background removal.** ResNet18 alone captures colour poorly, so colour gets its own features, built by `colour_features.py` into `features/colour_<split>.npz`. The choice comes from `experiments/compare_colour_features.py` (results in `experiments/compare_colour_features.csv`), which trains the same KNN on each kind of feature and scores it on validation. ResNet18 alone reaches 0.193 macro F1; adding any colour histogram raises it, and the three best options are within 0.007 of each other:

  | Features | Macro F1 | Accuracy |
  |---|---|---|
  | ResNet18 + HSV 18x6x6, white background removed | 0.265 | 0.596 |
  | ResNet18 + HSV 18x6x6, background estimated from the border removed | 0.263 | 0.598 |
  | ResNet18 + RGB 8x8x8, whole image | 0.258 | 0.562 |

  Macro F1 is the metric that decides, and on it the difference is too small to matter: it is a single validation score, so a gap of 0.007 is within what another sample of images could change. Accuracy does differ (about 3.5 points), but accuracy is not the metric chosen for this problem. So the option that keeps all the information is preferred: the other two rely on heuristics to decide which pixels are background (a fixed white threshold, or the median colour of the border), which hold for these catalogue photos but are not guaranteed to generalise to other photos, such as products on a coloured background or white products on white. The whole-image histogram makes no assumption about the background. Grayscale images are not in the colour archives.

## Models

- **Models chosen:** a dummy classifier (always the most frequent class) as the baseline, KNN, SVM, KMeans, a neural network (MLP) and a convolutional neural network.
- **Two training scripts, split by what the models read.** `train_features.py` trains the scikit-learn models on the ResNet18 features (dummy, KNN, SVM, KMeans). `train_images.py` will train the PyTorch models on the images. Everything around the model changes with the input (data loading, library, GPU, how hyperparameters are tuned), while inside each script only the model itself changes.
- **The neural network is an MLP that reads the raw pixels; the CNN is ResNet18 fine-tuned on the images.** Both get the same input, so comparing them shows what convolutions add: the MLP sees each pixel on its own and does not know which pixels are neighbours, while the CNN applies the same filters across the whole image. The CNN starts from ImageNet weights (transfer learning), which works much better than training from scratch with about 30,000 images.
- **KMeans gets one cluster per class, and each cluster is named after the most common label inside it.** KMeans does not use labels, so this mapping is what turns it into a classifier. It is kept as a comparison, not as one of the supervised models.

## Model selection and evaluation

- **Hyperparameters are searched with stratified K-fold cross-validation on train only; the validation split chooses between models; test is used once, on the final model.** No decision (model, hyperparameters, metric) is taken by looking at test, so its result is an honest estimate. Stratified folds keep the class proportions in every fold, which matters because the classes are very unbalanced.
- **The hyperparameter search optimises macro F1 (`f1_macro`), not accuracy, because the classes are very unbalanced.** In train, Topwear is 34.7% of `subCategory` and 80 of the 142 `articleType` classes have fewer than 50 images. Accuracy, and also weighted F1, are dominated by the big classes: a model that ignores every rare class still scores well (the dummy reaches 0.35 accuracy on `subCategory` without looking at the image). Macro F1 averages the F1 of each class with the same weight, so failing the rare classes lowers it as much as failing the common ones. The price is visible in KNN: macro F1 picks K=1, which helps the rare classes, while accuracy would pick K=5 or 15 with distance weights, which is better on the common ones.
- **The search runs on a random sample of 8,000 training images, and the chosen parameters are then trained on the whole train.** A full search on all 31,095 images would take hours for the SVM. The spread between folds (`std_test_score`, about 0.01–0.03 in macro F1) is smaller than the gap between clearly different settings (K=1 against K=31 differs by about 0.2 on `articleType`), but not between the top few, which score almost the same: any of them would be a reasonable choice.
- **ROC curves are one-vs-rest, and only the 10 most frequent test classes are drawn, with the legend outside the axes.** With more than 100 classes the legend covered the curves. The AUC of every class is still saved in `metrics.json`.
- **KMeans has no class probabilities, so it gets no ROC curve.**

## Code structure

- **Scripts are run as modules from the project root** (`python -m evaluation knn`), so they can import the shared modules.
- **One script per task, shared by every model, instead of one copy per model folder.** The per-model copies of `common.py`, `evaluate.py`, `infer.py` and `train.py` were identical except for the paths. Now `common.py` loads data and models, `evaluation.py` evaluates, `infer.py` predicts one image and `train_features.py` trains. A model's name gives its paths: `models/<model>.pkl` and `<model>/results`. Each target reads the archive `common.features_path` gives it: `features/<split>.npz` for subCategory and articleType, `features/colour_<split>.npz` for baseColour, and `infer.py` builds the same inputs for a new image.
