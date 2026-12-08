#!/usr/bin/env bash
# Usage: DATASET=/data/insplad-seg bash scripts/run_baselines.sh [phase ...]
# Phases: split materialize sedifferent vanilla adn2 anomalib rdpp yolo evaluate postprocess select
# select_config compare (default: split materialize sedifferent anomalib yolo evaluate, in this order).
# vanilla exports sedifferent-baseline (default pixel head, no choice on validation) and adn2 trains a
# pixel head per ADN2_RECIPES; both reuse the first image head found under IMAGE_HEADS (vanilla
# trains it when there is none) and the image scores of the first export in IMAGE_SCORES, and skip
# the pixel heads already trained (adn2-baseline reuses those of vanilla). adn2 exports ADN2_VARIANTS;
# compare bootstraps every method against REFERENCE (default sedifferent; others write
# comparison_<REFERENCE>.csv). select_config chooses one configuration per method (SELECT_METHODS) and one for the pooled
# ADN2 training options (adn2-train), shared by every class, with SELECT_VARIANTS competing.
# PARALLEL=1 runs one process per class in the sedifferent, anomalib and yolo phases.
# NUM_WORKERS sets the DataLoader workers of every phase (default 0; each worker needs /dev/shm).
# SEED other than 42 writes to splits_seed<SEED>/, data_splits_seed<SEED>/ and results_seed<SEED>/.
set -euo pipefail

DATASET=${DATASET:?set DATASET to the dataset root, e.g. /data/insplad-seg}
CLASSES=${CLASSES:-"glass-insulator lightning-rod-suspension vari-grip"}
REPO_PY=${REPO_PY:-.venv/bin/python}
BASELINES_PY=${BASELINES_PY:-.venv-baselines/bin/python}
PARALLEL=${PARALLEL:-0}
SEED=${SEED:-42}
RECIPE=${RECIPE:-best_per_class}
METHODS=${METHODS:-"patchcore padim cflow efficient_ad"}
TTA=${TTA:-0}
VARIANTS=${VARIANTS:-}
FROM_CHECKPOINT=${FROM_CHECKPOINT:-0}
ADN2_RECIPES=${ADN2_RECIPES:-"baseline train_fn012 train_fn0 train_c19 train_fn012_c19"}
ADN2_VARIANTS=${ADN2_VARIANTS:-plain}
SELECT_METHODS=${SELECT_METHODS:-"adn2-baseline patchcore dinomaly cflow reverse_distillation efficient_ad rdpp"}
SELECT_VARIANTS=${SELECT_VARIANTS:-plain}
REFERENCE=${REFERENCE:-sedifferent}
export NUM_WORKERS=${NUM_WORKERS:-0}
DATASET_NAME=$(basename "$DATASET")
PHASES=${*:-"split materialize sedifferent anomalib yolo evaluate"}

SUFFIX=$([ "$SEED" = 42 ] && echo "" || echo "_seed$SEED")
SPLITS=splits$SUFFIX
SPLITS_ROOT=data_splits$SUFFIX
RESULTS=${RESULTS:-results$SUFFIX}
TTA_FLAG=$([ "$TTA" = 1 ] && echo "--tta" || echo "")
VARIANT_FLAG=$([ -n "$VARIANTS" ] && echo "--variants $VARIANTS" || echo "")
CHECKPOINT_FLAG=$([ "$FROM_CHECKPOINT" = 1 ] && echo "--from_checkpoint" || echo "")
IMAGE_HEADS=${IMAGE_HEADS:-"$RESULTS/sedifferent/runs $RESULTS/sedifferent-baseline/runs"}
IMAGE_SCORES=${IMAGE_SCORES:-"sedifferent sedifferent-baseline"}
ADN2_FLAGS="--image_head_from $IMAGE_HEADS --image_scores_from $IMAGE_SCORES --reuse"

cd "$(dirname "$0")/.."
mkdir -p logs

run() {
    local name=$1
    shift
    echo "== $name ($(date '+%F %T'))"
    "$@" 2>&1 | tee "logs/$name$SUFFIX.log"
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

COMMON="--dataset_name $DATASET_NAME --splits_root $SPLITS_ROOT --results $RESULTS"

for phase in $PHASES; do
    case $phase in
        split)
            run split "$REPO_PY" -m baselines.make_split --dataset "$DATASET" --classes $CLASSES \
                --seed "$SEED" --splits "$SPLITS" ;;
        materialize)
            run materialize "$REPO_PY" -m baselines.materialize --dataset "$DATASET" --classes $CLASSES \
                --splits "$SPLITS" --splits_root "$SPLITS_ROOT" ;;
        sedifferent)
            run_per_class "sedifferent-$RECIPE" "$REPO_PY" -m baselines.run_sedifferent $COMMON \
                --recipe "$RECIPE" ;;
        vanilla)
            run_per_class sedifferent-baseline "$REPO_PY" -m baselines.run_sedifferent $COMMON \
                --recipe baseline $ADN2_FLAGS ;;
        adn2)
            for recipe in $ADN2_RECIPES; do
                pixel_from=""
                if [ "$recipe" = baseline ] && [ -d "$RESULTS/sedifferent-baseline/runs" ]; then
                    pixel_from="--pixel_heads_from $RESULTS/sedifferent-baseline/runs"
                fi
                run_per_class "adn2-$recipe" "$REPO_PY" -m baselines.run_sedifferent $COMMON \
                    --recipe "$recipe" --name "adn2-$recipe" --variants $ADN2_VARIANTS \
                    $ADN2_FLAGS $pixel_from
            done ;;
        anomalib)
            run_per_class anomalib "$BASELINES_PY" -m baselines.run_anomalib $COMMON \
                --methods $METHODS --work_dir "$RESULTS/anomalib_work" --num_workers "$NUM_WORKERS" \
                --seed "$SEED" $TTA_FLAG $VARIANT_FLAG $CHECKPOINT_FLAG ;;
        rdpp)
            run_per_class rdpp "$BASELINES_PY" -m baselines.run_rdpp $COMMON \
                --work_dir "$RESULTS/rdpp_work" --num_workers "$NUM_WORKERS" --seed "$SEED" \
                $VARIANT_FLAG $CHECKPOINT_FLAG ;;
        yolo)
            run_per_class yolo "$BASELINES_PY" -m baselines.run_yolo --dataset "$DATASET" $COMMON \
                --splits "$SPLITS" --work_dir "$RESULTS/yolo_work" --workers "$NUM_WORKERS" \
                --seed "$SEED" ;;
        evaluate)
            run evaluate "$REPO_PY" -m baselines.evaluate_maps $COMMON ;;
        postprocess)
            run postprocess "$REPO_PY" -m baselines.postprocess_maps $COMMON ;;
        select)
            run select "$REPO_PY" -m baselines.select_variant --results "$RESULTS" ;;
        select_config)
            methods=$(for m in $SELECT_METHODS; do if [ -d "$RESULTS/$m" ]; then echo "$m"; fi; done)
            adn2=$(for r in $ADN2_RECIPES; do echo "adn2-$r"; done)
            run select_config "$REPO_PY" -m baselines.select_config $COMMON --methods $methods \
                --variants $SELECT_VARIANTS --loco
            run select_config-adn2 "$REPO_PY" -m baselines.select_config $COMMON --methods $adn2 \
                --name adn2-train --variants $SELECT_VARIANTS --loco ;;
        compare)
            output=$([ "$REFERENCE" = sedifferent ] && echo comparison.csv || echo "comparison_$REFERENCE.csv")
            run "compare-$REFERENCE" "$REPO_PY" -m baselines.compare $COMMON --reference "$REFERENCE" \
                --output "$output" ;;
        *)
            echo "unknown phase: $phase" >&2
            exit 1 ;;
    esac
done
