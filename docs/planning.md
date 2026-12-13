# Planning: what was planned and what was done

The project's first plan, updated at the end with what was actually done. The reason behind each decision, with its numbers, is in [design_decisions.md](../design_decisions.md).

## Stages

| Stage | Planned | Done |
|---|---|---|
| 1. Data | Split the data | `splitData.py`: 70 / 20 / 10 split stratified by articleType, fixed seed. `eda.py`: missing values, class balance and attribute associations. |
| 2. Features | Extract features from the images into `features/` | ResNet18 (ImageNet) features, 512 per image. For baseColour, an RGB 8x8x8 histogram is added and grayscale images are left out, chosen by `experiments/compare_colour_features.py`. Augmented copies of train for KNN and KMeans. |
| 3. Training | Models from less to more complex, saved to `models/` | Hyperparameters searched on train only: stratified K-fold for the feature models, a held-out 20% of train with early stopping for the networks. |
| 4. Evaluation | Metrics as JSON and plots | Validation chooses the model, test is used once to report. `evaluation.py` writes `metrics.json`, confusion matrices, ROC and precision-recall curves. |
| 5. Inference | Inference in the dashboard | `infer.py` predicts one image from the command line. The dashboard shows results only; inference in it was left out. |

## Models

Planned: dummy, SVM, KNN, KMeans, an MLP and a CNN. All six were built, and four more came out of the experiments:

- `knn_augmented` and `kmeans_augmented`: the same models, also trained on augmented copies of train.
- `mlp_features`: the MLP's size on the SVM's input, to tell the effect of the input from that of the classifier.
- `cnn_per_target`: the CNN with, for each target, the heads it scored best with (the colour head lowered the shape targets).

**Final model: the SVM**, with the best mean validation macro F1 (0.592, against 0.587 for the CNN per target).

## Metrics

Planned: precision, recall, accuracy, F1, the classification report, ROC and confusion matrix. All are saved, and two decisions were added:

- **Macro F1 is the metric that chooses**, because the classes are very unbalanced: accuracy is decided by the big classes (the dummy reaches 0.35 on subCategory without looking at the image).
- Precision-recall curves and mean average precision were added, which say more than ROC when the positive class is rare.

## Not planned, added along the way

- Experiments on train alone: MLP capacity, data augmentation, one network for the three targets or one per target.
- Whether the problem is a lack of data: F1 of every class against its train images, and learning curves of KNN and the MLP.
- The results dashboard (`dashboard/`), made entirely by AI.
- The report and the slides (`report/`).
