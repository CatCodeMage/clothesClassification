# Design decisions

Each decision says what was chosen and why, so it does not have to be discussed again.

## Data

- **Targets: `subCategory`, `articleType` and `baseColour`.** They describe what the product is and what it looks like, and all three can be read from the photo. The other columns of styles.csv (season, year, usage, product name) are not visible in the image, so they are not predicted and not used as inputs.
- **Split: 70% train, 20% validation, 10% test, stratified by `articleType`.** `articleType` almost always fixes `subCategory`, so stratifying by it keeps the class proportions of both in every split. The seed is fixed, so the split is reproducible.
- **Rows whose `baseColour` is missing are invalid and are dropped from every split.** There are 13 in train, 2 in validation and none in test. A missing colour is not a real colour: kept as an `"Unknown"` class, the models would learn to predict "Unknown" from images that do have a colour, and at evaluation those rows have no true label to compare with. Dropping 15 of about 40,000 rows loses nothing. With them gone, `baseColour` has 46 classes. They are dropped in `batch_extractor.prepare_dataframe`, so they are not in the feature archives and no model trains or is evaluated on them.
- **Grayscale images are left out of everything about `baseColour`, but kept for `subCategory` and `articleType`.** The EDA found 298 of them in train (out of 31,108; the rest are RGB). A gray photo still shows the shape of the product, but its colour cannot be seen, so its colour label would teach the model something impossible and would count as an unfair error at evaluation. *Not applied yet: it will be done when each target gets its own data pipeline.*
- **The EDA only looks at the training split, and only at the three target columns.** Looking at validation or test would mean drawing conclusions from data kept aside for choosing and checking the final model. The other columns are not used by any model, so describing them adds nothing.

## Features

- **Feature extractor: torchvision ResNet18 (BSD-3, ImageNet weights) with the last layer removed, giving 512 features per image.** It is small, fast on the GPU and gives the classical models a compact description of each image. Images are padded to 224x224 with white instead of cropped, so no part of the product is lost; the photos already have a white background.
- **The same 512 features feed one classifier per target.** The vector describes the whole image and each classifier learns which part of it matters for its target. Because ResNet18 was trained to recognise objects, its features capture shape well and colour poorly, which is why `baseColour` is the hardest target for the feature-based models.

## Models

- **Models chosen:** a dummy classifier (always the most frequent class) as the baseline, KNN, SVM, KMeans, a neural network (MLP) and a convolutional neural network.
- **Two training scripts, split by what the models read.** `train_features.py` trains the scikit-learn models on the ResNet18 features (dummy, KNN, SVM, KMeans). `train_images.py` will train the PyTorch models on the images. Everything around the model changes with the input (data loading, library, GPU, how hyperparameters are tuned), while inside each script only the model itself changes.
- **The neural network is an MLP that reads the raw pixels; the CNN is ResNet18 fine-tuned on the images.** Both get the same input, so comparing them shows what convolutions add: the MLP sees each pixel on its own and does not know which pixels are neighbours, while the CNN applies the same filters across the whole image. The CNN starts from ImageNet weights (transfer learning), which works much better than training from scratch with about 30,000 images.
- **KMeans gets one cluster per class, and each cluster is named after the most common label inside it.** KMeans does not use labels, so this mapping is what turns it into a classifier. It is kept as a comparison, not as one of the supervised models.

## Model selection and evaluation

- **Hyperparameters are searched with stratified K-fold cross-validation on train only; the validation split chooses between models; test is used once, on the final model.** No decision (model, hyperparameters, metric) is taken by looking at test, so its result is an honest estimate. Stratified folds keep the class proportions in every fold, which matters because the classes are very unbalanced.
- **ROC curves are one-vs-rest, and only the 10 most frequent test classes are drawn, with the legend outside the axes.** With more than 100 classes the legend covered the curves. The AUC of every class is still saved in `metrics.json`.
- **KMeans has no class probabilities, so it gets no ROC curve.**

## Code structure

- **Scripts are run as modules from the project root** (`python -m evaluation knn`), so they can import the shared modules.
- **One script per task, shared by every model, instead of one copy per model folder.** The per-model copies of `common.py`, `evaluate.py`, `infer.py` and `train.py` were identical except for the paths. Now `common.py` loads data and models, `evaluation.py` evaluates, `infer.py` predicts one image and `train_features.py` trains. A model's name gives its paths: `models/<model>.pkl` and `<model>/results`.
