#!/bin/bash
# Training script for physical model to 30000 iterations

export CUDA_VISIBLE_DEVICES=0
DATASET="${DATASET:-/2TB/water-splatting.3/underwater dataset/coral_undistorted}"
OUTPUT="${DATASET}/experiments/coral_tau0.2-$(date +%Y%m%d_%H%M%S)"

echo "============================================"
echo "Physical Model Training: 30000"
echo "============================================"
echo "Dataset: ${DATASET}"
echo "Output: ${OUTPUT}"
echo "============================================"

# Create output directory
mkdir -p "${OUTPUT}"
cp "${DATASET}/masks_aligned/mask_report.json" "${OUTPUT}mask_report.json"

# Activate conda environment

python train.py \
    -s "${DATASET}" \
    --aligned_depth_dir "${ALIGNED_DEPTH_DIR:-depths_aligned}" \
    -m "${OUTPUT}" \
    --iterations 30000 \
    --test_iterations 30000 \
    --save_iterations 30000 \
    --checkpoint_iterations 30000 \
    --do_seathru \
    --eval \
    --seed 0 \
    --use_physical_model \
    --use_pose_appearance \
    --use_multiview_mask \
    --mono_grad_lambda 0.025 \
    --pose_appearance_lr 0.0001 \
    --pose_appearance_reg 0.05 \
    --seathru_from_iter 10000 \
    --exp physical_30k \
    --use_bs_residual \
    --use_wb_loss \
    --use_lp_loss \
    --use_opacity_prior \
    2>&1 | tee "${OUTPUT}/training.log"

echo "============================================"
echo "Training complete!"
echo "Results saved to: ${OUTPUT}"
echo "============================================"