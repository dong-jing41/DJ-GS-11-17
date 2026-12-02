#!/bin/bash
# Training script for physical model to 30000 iterations

export CUDA_VISIBLE_DEVICES=0
DATASET="/2TB/water-splatting.3/undistorted_seathrunerf_dataset/JapaneseGradens-RedSea/"
OUTPUT="${DATASET}/experiments/physical_30k/best10.7(5)pose"

echo "============================================"
echo "Physical Model Training: 30000"
echo "============================================"
echo "Dataset: ${DATASET}"
echo "Output: ${OUTPUT}"
echo "============================================"

# Create output directory
mkdir -p "${OUTPUT}"

# Activate conda environment

set -e
set -o pipefail

# 备份当前测试图片，只备份一次
if [ ! -e "${OUTPUT}/test_pose_half" ]; then
    cp -a "${OUTPUT}/test" "${OUTPUT}/test_pose_half"
fi

# 加载已有权重，只渲染测试视角
python render_uw.py \
    -s "${DATASET}" \
    -m "${OUTPUT}" \
    --iteration 30000 \
    --eval \
    --seathru \
    --use_physical_model \
    --skip_train

# 只计算测试集指标
python metrics.py \
    -m "${OUTPUT}" \
    --comparison_dir with_water \
    --skip_train \
    2>&1 | tee "${OUTPUT}/metrics_render_only.log"