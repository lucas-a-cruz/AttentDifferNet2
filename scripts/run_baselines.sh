#!/usr/bin/env bash
# Usage: DATASET=/data/insplad-seg bash scripts/run_baselines.sh [phase ...]
# Phases: split materialize sedifferent anomalib yolo evaluate (default: all, in this order).
set -euo pipefail

DATASET=${DATASET:?set DATASET to the dataset root, e.g. /data/insplad-seg}
CLASSES=${CLASSES:-"glass-insulator lightning-rod-suspension vari-grip"}
REPO_PY=${REPO_PY:-.venv/bin/python}
BASELINES_PY=${BASELINES_PY:-.venv-baselines/bin/python}
DATASET_NAME=$(basename "$DATASET")
PHASES=${*:-"split materialize sedifferent anomalib yolo evaluate"}

cd "$(dirname "$0")/.."
mkdir -p logs

run() {
    local phase=$1
    shift
    echo "== $phase ($(date '+%F %T'))"
    "$@" 2>&1 | tee "logs/$phase.log"
}

for phase in $PHASES; do
    case $phase in
        split)
            run split "$REPO_PY" -m baselines.make_split --dataset "$DATASET" --classes $CLASSES ;;
        materialize)
            run materialize "$REPO_PY" -m baselines.materialize --dataset "$DATASET" --classes $CLASSES ;;
        sedifferent)
            run sedifferent "$REPO_PY" -m baselines.run_sedifferent --classes $CLASSES \
                --dataset_name "$DATASET_NAME" ;;
        anomalib)
            run anomalib "$BASELINES_PY" -m baselines.run_anomalib --classes $CLASSES \
                --dataset_name "$DATASET_NAME" ;;
        yolo)
            run yolo "$BASELINES_PY" -m baselines.run_yolo --classes $CLASSES --dataset "$DATASET" \
                --dataset_name "$DATASET_NAME" ;;
        evaluate)
            run evaluate "$REPO_PY" -m baselines.evaluate_maps --dataset_name "$DATASET_NAME" ;;
        *)
            echo "unknown phase: $phase" >&2
            exit 1 ;;
    esac
done
