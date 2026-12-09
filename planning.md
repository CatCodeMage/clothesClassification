# KAGGLE CASE PLANNING

## Stages
1. Preprocessing
2. Training
3. Evaluation
4. Inference (dashboard)

### Preprocessing
Extract features from images and store batches in features/

### Training
Run different models from less to more complex and store them in models/

Models chosen:
- Dummy Classifier (most frequent class)
- Support Vector Machine
- KNN
- K-means
- Neural Networks
- Convolutional Neural Networks

### Evaluation
Store metrics (JSON) and plots, and show them in a local web dashboard.

Metrics:
- Precision
- Recall
- Accuracy
- F1

- Classification report (metrics)

Plots:
- ROC Curve
- ROC_AUC
- Confusion matrix

### Inference
In each model, extract its features and predict. Make inference in web dashboard.

## Decisions
- Feature extractor: torchvision ResNet18 (BSD-3, ImageNet weights) with the last layer removed, giving 512 features per image; images are padded to 224x224 with white instead of cropped.
- Targets: subCategory, articleType and baseColour. The split is stratified by articleType, which almost always fixes subCategory.
- ROC plots: one-vs-rest; only the 10 most frequent test classes are drawn and the legend goes outside the axes, because with 100+ classes it hid the curves. The AUC of every class is still saved in metrics.json.
- One evaluation script for every model instead of one copy per model folder, which were identical except for the paths: `python -m evaluation <model>` reads models/<model>.pkl and writes <model>/results. KMeans has no class probabilities, so it gets no ROC.
- One inference script for every model, for the same reason: `python -m infer <model> [image]`.
- Shared code lives in common.py at the project root. The identical common.py in each model folder goes away once train and infer are unified the same way.
