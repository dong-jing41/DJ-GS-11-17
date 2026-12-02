#!/bin/bash
# Training script for physical model to 50000 iterations (Ubuntu version)
# Trains from scratch (iteration 0)
#
# USAGE:
#   1. Modify DATASET path below to match your Ubuntu setup
#   2. Make executable: chmod +x train_physical_50k_ubuntu.sh
#   3. Run: ./train_physical_50k_ubuntu.sh

# ===== MODIFY THESE PATHS FOR YOUR SYSTEM =====
DATASET="/2TB/water-splatting.3/undistorted_seathrunerf_dataset/IUI3-RedSea" #<-- CHANGE THIS
# ==============================================

OUTPUT="${DATASET}/experiments/physical_50k/physical_depth_mask_pose_refine"
LOGFILE="${OUTPUT}/training_$(date +%Y%m%d_%H%M%S).log"

# Create output directory
mkdir -p "${OUTPUT}"

echo "============================================"
echo "Physical Model Training: 0 -> 50000"
echo "============================================"
echo "Dataset: ${DATASET}"
echo "Output: ${OUTPUT}"
echo "Log: ${LOGFILE}"
echo "============================================"

# Activate conda environment
eval "$(conda shell.bash hook)"
conda activate seasplat_py310

# Run training with logging (from scratch)
python train.py \
    -s "${DATASET}" \
    -m "${OUTPUT}" \
    --iterations 30000 \
    --test_iterations 30000 \
    --save_iterations 30000 \
    --checkpoint_iterations 30000 \
    --do_seathru \
    --use_physical_model \
    --seathru_from_iter 15000 \
    --eval \
    --opacity_reset_interval 3000 \
    --opacity_prior_lambda 0.05 \
    --lambda_dssim 0.4 \
    2>&1 | tee "${LOGFILE}"

echo "============================================"
echo "Training complete!"
echo "Results: ${OUTPUT}"
echo "Log: ${LOGFILE}"
echo "============================================"
echo ""
echo "To view TensorBoard:"
echo "  tensorboard --logdir ${OUTPUT}"
