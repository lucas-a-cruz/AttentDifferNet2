#!/usr/bin/env bash
# Usage: DATASET=/data/insplad-seg bash scripts/run_baselines.sh [phase ...]
# Phases: split materialize sedifferent anomalib yolo evaluate (default: all, in this order).
# PARALLEL=1 runs one process per class in the sedifferent, anomalib and yolo phases.
set -euo pipefail

DATASET=${DATASET:?set DATASET to the dataset root, e.g. /data/insplad-seg}
CLASSES=${CLASSES:-"glass-insulator lightning-rod-suspension vari-grip"}
REPO_PY=${REPO_PY:-.venv/bin/python}
BASELINES_PY=${BASELINES_PY:-.venv-baselines/bin/python}
PARALLEL=${PARALLEL:-0}
DATASET_NAME=$(basename "$DATASET")
PHASES=${*:-"split materialize sedifferent anomalib yolo evaluate"}

cd "$(dirname "$0")/.."
mkdir -p logs

run() {
    local name=$1
    shift
    echo "== $name ($(date '+%F %T'))"
    "$@" 2>&1 | tee "logs/$name.log"
}

run_per_class() {
    local phase=$1
    shift
    if [ "$PARALLEL" != 1 ]; then
        run "$phase" "$@" --classes $CLASSES
        return
    fi
    local pids=()
    for class in $CLASSES; do
        run "$phase-$class" "$@" --classes "$class" > /dev/null &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do
        wait "$pid"
    done
}

for phase in $PHASES; do
    case $phase in
        split)
            run split "$REPO_PY" -m baselines.make_split --dataset "$DATASET" --classes $CLASSES ;;
        materialize)
            run materialize "$REPO_PY" -m baselines.materialize --dataset "$DATASET" --classes $CLASSES ;;
        sedifferent)
            run_per_class sedifferent "$REPO_PY" -m baselines.run_sedifferent \
                --dataset_name "$DATASET_NAME" ;;
        anomalib)
            run_per_class anomalib "$BASELINES_PY" -m baselines.run_anomalib \
                --dataset_name "$DATASET_NAME" ;;
        yolo)
            run_per_class yolo "$BASELINES_PY" -m baselines.run_yolo --dataset "$DATASET" \
                --dataset_name "$DATASET_NAME" ;;
        evaluate)
            run evaluate "$REPO_PY" -m baselines.evaluate_maps --dataset_name "$DATASET_NAME" ;;
        *)
            echo "unknown phase: $phase" >&2
            exit 1 ;;
    esac
done
