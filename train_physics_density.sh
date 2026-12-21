#!/usr/bin/env bash
# Run the unchanged 30k training configuration with optional density control.
# Set explicit matching Depth Pro 2 aligned-depth and multiview-mask directories.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
: "${DATASET:?Set DATASET to the scene directory}"
: "${ALIGNED_DEPTH_DIR:?Set ALIGNED_DEPTH_DIR to the aligned depth folder}"
: "${ALIGNED_MASK_DIR:?Set ALIGNED_MASK_DIR to the matching mask folder}"
MODE="${MODE:-joint}"
GPU="${GPU:-0}"
SEED="${SEED:-0}"
OUTPUT="${OUTPUT:-${DATASET}/experiments/physics_density_${MODE}_$(date +%Y%m%d_%H%M%S)}"
if [[ ! -f "${DATASET}/${ALIGNED_DEPTH_DIR}/alignment_report.json" ]]; then
    echo "Missing alignment report: ${DATASET}/${ALIGNED_DEPTH_DIR}" >&2
    exit 1
fi
if [[ ! -d "${DATASET}/${ALIGNED_MASK_DIR}" ]]; then
    echo "Missing mask directory: ${DATASET}/${ALIGNED_MASK_DIR}" >&2
    exit 1
fi
if [[ -e "${OUTPUT}/cfg_args" || -e "${OUTPUT}/training.log" ]]; then
    echo "Output already contains a run: ${OUTPUT}" >&2
    exit 1
fi
mkdir -p "${OUTPUT}"
cp "${DATASET}/${ALIGNED_DEPTH_DIR}/alignment_report.json" "${OUTPUT}/alignment_report.json"
if [[ -f "${DATASET}/${ALIGNED_MASK_DIR}/mask_report.json" ]]; then
    cp "${DATASET}/${ALIGNED_MASK_DIR}/mask_report.json" "${OUTPUT}/mask_report.json"
fi
DENSITY_ARGS=()
case "${MODE}" in
    baseline) ;;
    joint|attenuation|reliability|depth)
        DENSITY_ARGS=(--use_physics_density --physics_density_mode "${MODE}"
            --physics_density_lambda "${DENSITY_LAMBDA:-0.5}"
            --physics_density_start_iter "${DENSITY_START:-11000}"
            --physics_density_warmup "${DENSITY_WARMUP:-1000}"
            --physics_density_max_weight "${DENSITY_MAX_WEIGHT:-1.5}")
        ;;
    *) echo "Invalid MODE: ${MODE}" >&2; exit 1 ;;
esac
export CUDA_VISIBLE_DEVICES="${GPU}"
python -u train.py \
    -s "${DATASET}" -m "${OUTPUT}" \
    --aligned_depth_dir "${ALIGNED_DEPTH_DIR}" --aligned_mask_dir "${ALIGNED_MASK_DIR}" \
    --iterations 30000 --test_iterations 30000 --save_iterations 30000 --checkpoint_iterations 30000 \
    --do_seathru --eval --seed "${SEED}" --use_physical_model --use_pose_appearance \
    --use_multiview_mask --mono_grad_lambda 0.025 --pose_appearance_lr 0.0001 \
    --pose_appearance_reg 0.05 --seathru_from_iter 10000 --exp "physics_density_${MODE}" \
    --use_bs_residual --use_wb_loss --use_lp_loss --use_opacity_prior \
    "${DENSITY_ARGS[@]}" "$@" 2>&1 | tee "${OUTPUT}/training.log"
