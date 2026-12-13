#!/usr/bin/env bash
# The runs still missing, for the powerful PC. Run from the project root after git pull:
#
#     bash run_remaining.sh
#
# It needs what the earlier runs left on that PC (not in git): dataset/, features/, models/ (mlp.pt,
# cnn.pt, knn.pkl, svm.pkl), cnn/results/search.csv and cnn/results/search.csv. Each step writes its
# output to logs/<step>.log; a failed step is reported and the next one still runs. The longest step goes
# last. At the end everything is zipped into resultados.zip. About 4 to 5 hours in all.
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

# 1. The target-set experiment of the CNN with three seeds instead of one (about 2 hours 15 minutes):
#    with one seed, a difference of 0.03 between target sets could be luck. It rewrites cnn_target_sets.csv.
run_step target_sets_cnn experiments.neural_networks.target_sets cnn --seeds 42 43 44

# 2. The CNN per target: each target keeps the heads it scored best with in step 1 (mean of the seeds),
#    and the networks that choice needs are trained on the whole of train (about 20 minutes each).
#    Then scored on test like every model; validation decides against the SVM.
run_step train_cnn_per_target train_cnn_per_target
run_step evaluate_cnn_per_target evaluation cnn_per_target

# 3. The MLP on the ResNet18 features, the SVM's input, instead of the pixels (CPU, under an hour).
run_step train_mlp_features train_features mlp_features
run_step evaluate_mlp_features evaluation mlp_features

# 4. Validation F1 per class for every model that can be chosen (minutes).
run_step class_size experiments.data_amount.class_size knn mlp cnn svm cnn_per_target mlp_features

zip_existing resultados.zip \
    "$LOG_DIR" \
    cnn_per_target/results mlp_features/results cnn_*/results \
    models/cnn_*.pt models/cnn_per_target.json models/mlp_features.pkl \
    experiments/data_amount/class_size* \
    experiments/neural_networks/cnn_target_sets.*

if [ ${#FAILED_STEPS[@]} -eq 0 ]; then
    echo "Every step finished."
else
    echo "Failed steps: ${FAILED_STEPS[*]}"
fi
