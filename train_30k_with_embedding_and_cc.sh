#!/bin/bash
# Full training: 30000 iterations with BOTH appearance embedding AND color correction
# Combining per-image parameter adjustments for best quality

# Set paths
DATASET_PATH="/root/autodl-tmp/SeathruNeRF_dataset/Curasao"
OUTPUT_PATH="/root/autodl-tmp/SeathruNeRF_dataset/Curasao/experiments/02052026/train_30k_embed_cc"

# Training parameters
ITERATIONS=30000
SEATHRU_FROM_ITER=10000
BS_AT_LR=0.001

echo "============================================================"
echo "Full Training: Physical Model + Embedding + Color Correction"
echo "============================================================"
echo "Dataset: $DATASET_PATH"
echo "Output: $OUTPUT_PATH"
echo "Iterations: $ITERATIONS"
echo "SeaThru starts at: $SEATHRU_FROM_ITER"
echo ""
echo "Appearance Embedding: ENABLED (per-image theta_Z/theta_A)"
echo "Color Correction: ENABLED (per-image white balance)"
echo "============================================================"
echo ""

python train.py \
    --source_path $DATASET_PATH \
    --model_path $OUTPUT_PATH \
    --eval \
    --do_seathru \
    --use_physical_model \
    --use_appearance_embedding \
    --use_embed_camera_rotation \
    --embed_dim 32 \
    --zenith_scale 20.0 \
    --azimuth_scale 90.0 \
    --use_color_correction \
    --color_correction_lr 0.001 \
    --color_correction_reg 0.01 \
    --seathru_from_iter $SEATHRU_FROM_ITER \
    --iterations $ITERATIONS \
    --test_iterations 30000 \
    --save_iterations 10000 30000 \
    --checkpoint_iterations 10000 20000 30000 \
    --bs_at_lr $BS_AT_LR \
    --use_wb_loss \
    --wb_loss_lambda 0.1 \
    --use_dcp_loss \
    --dcp_loss_lambda 1.0 \
    --use_gw_loss \
    --gw_loss_lambda 0.1 \
    --use_rgb_sat_loss \
    --sat_loss_lambda 2.0 \
    --port 6010 \
    --exp train_30k_embed_cc

echo ""
echo "============================================================"
echo "Training completed!"
echo "Check output at: $OUTPUT_PATH"
echo "============================================================"
