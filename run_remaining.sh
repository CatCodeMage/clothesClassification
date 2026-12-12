#!/usr/bin/env bash
# The runs still missing, for the powerful PC. Run from the project root after git pull:
#
#     bash run_remaining.sh
#
# It needs what the earlier runs left on that PC (not in git): dataset/, features/, models/mlp.pt,
# models/cnn.pt, mlp/results/search.csv and cnn/results/search.csv. Each step writes its output to
# logs/<step>.log; a failed step is reported and the next one still runs. The SVM goes last because it
# takes the longest. At the end everything is zipped: resultados.zip (results, logs and the small models)
# and modelos_grandes.zip (knn_augmented and svm, too big for a chat).
#
# Set PYTHON to the virtual environment's python if "python" is not it, e.g. PYTHON=.venv/bin/python bash run_remaining.sh

PYTHON="${PYTHON:-python}"
LOG_DIR="logs"
FAILED_STEPS=()
mkdir -p "$LOG_DIR"

run_step() {
    local step_name="$1"
    shift
    echo "[$(date +%H:%M)] $step_name: $*"
    if "$PYTHON" -m "$@" > "$LOG_DIR/$step_name.log" 2>&1; then
        echo "[$(date +%H:%M)] $step_name done"
    else
        echo "[$(date +%H:%M)] $step_name FAILED, see $LOG_DIR/$step_name.log"
        FAILED_STEPS+=("$step_name")
    fi
}

# Zip the given files and folders that exist, with Python so that no zip tool is needed.
zip_existing() {
    "$PYTHON" -c '
import sys, zipfile
from pathlib import Path
archive_name, paths = sys.argv[1], [Path(path) for path in sys.argv[2:] if Path(path).exists()]
with zipfile.ZipFile(archive_name, "w", zipfile.ZIP_DEFLATED) as archive:
    for path in paths:
        for file in [path] if path.is_file() else sorted(path.rglob("*")):
            archive.write(file)
print(f"Zipped {len(paths)} paths into {archive_name}")
' "$@"
}

# 1. Feature models with augmented copies of train (minutes).
run_step augmented_features augmented_features
run_step train_knn_augmented train_features knn --augmented
run_step train_kmeans_augmented train_features kmeans --augmented

# 2. Test evaluation of the feature models that lack it in the current format (minutes).
#    kmeans was evaluated by an older evaluation.py; it is not retrained.
run_step evaluate_kmeans evaluation kmeans
run_step evaluate_knn_augmented evaluation knn_augmented
run_step evaluate_kmeans_augmented evaluation kmeans_augmented

# 3. Network experiments on train alone (hours). The CNN runs one seed for time.
run_step augmentation_mlp experiments.neural_networks.augmentation_variants mlp
run_step augmentation_cnn experiments.neural_networks.augmentation_variants cnn --seeds 42
run_step target_sets_mlp experiments.neural_networks.target_sets mlp
run_step target_sets_cnn experiments.neural_networks.target_sets cnn --seeds 42

# 4. MLP learning curve: 10%, 25%, 50% and 100% of train (about an hour).
run_step learning_curve_mlp experiments.data_amount.learning_curve mlp

# 5. SVM, last: retrained with the current code, so it saves its validation macro F1, then evaluated on test.
run_step train_svm train_features svm
run_step evaluate_svm evaluation svm

# Results, logs and the small models in one zip; the big models apart.
zip_existing resultados.zip \
    "$LOG_DIR" \
    kmeans/results knn_augmented/results kmeans_augmented/results svm/results \
    experiments/neural_networks/*_augmentation.* experiments/neural_networks/*_target_sets.* \
    experiments/data_amount/mlp_learning_curve.* \
    models/kmeans_augmented.pkl
zip_existing modelos_grandes.zip models/knn_augmented.pkl models/svm.pkl

if [ ${#FAILED_STEPS[@]} -eq 0 ]; then
    echo "Every step finished."
else
    echo "Failed steps: ${FAILED_STEPS[*]}"
fi
