#!/bin/bash
# Training with learned embedding interpolation network
# Uses attention-based network to interpolate embeddings for test images
# Usage: bash train_learned_interp.sh [description]
# Example: bash train_learned_interp.sh "测试learned interpolation效果"

# ============================================================
# Configuration
# ============================================================
export CUDA_VISIBLE_DEVICES=0
DATASET_PATH="/2TB/xyq/water-descatter-gs/JapaneseGradens-RedSea/distorted"

# Get experiment name from command line or prompt
if [ -n "$1" ]; then
    EXP_NAME="$1"
else
    echo "请输入实验名称 (用于文件夹命名，如 test_interp_k10):"
    read -r EXP_NAME
fi

if [ -z "$EXP_NAME" ]; then
    # Fallback to timestamp if no name provided
    EXP_NAME="learned_interp_$(date +%Y%m%d_%H%M%S)"
fi

# Sanitize folder name (replace spaces with underscores, remove special chars)
EXP_NAME=$(echo "$EXP_NAME" | tr ' ' '_' | tr -cd '[:alnum:]_-')

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_PATH="/2TB/xyq/water-descatter-gs/JapaneseGradens-RedSea/distorted/experiments/${EXP_NAME}"
LOG_FILE="${OUTPUT_PATH}/training.log"

# Check if folder already exists
if [ -d "$OUTPUT_PATH" ]; then
    echo "警告: 文件夹已存在: ${OUTPUT_PATH}"
    echo "是否覆盖? (y/N):"
    read -r CONFIRM
    if [ "$CONFIRM" != "y" ] && [ "$CONFIRM" != "Y" ]; then
        echo "已取消"
        exit 1
    fi
fi

# Create output directory
mkdir -p "$OUTPUT_PATH"

# Save experiment info to README
cat > "${OUTPUT_PATH}/README.md" << EOF
# 训练实验 - ${EXP_NAME}

**时间**: $(date +"%Y-%m-%d %H:%M:%S")
**实验名称**: ${EXP_NAME}

## 配置
- **数据集**: ${DATASET_PATH}
- **GPU**: ${CUDA_VISIBLE_DEVICES}

## 关键参数
| 参数 | 值 |
|------|-----|
| iterations | 30000 |
| seathru_from_iter | 10000 |
| embed_dim | 32 |
| use_learned_interpolation | True |
| interp_hidden_dim | 64 |
| interp_num_heads | 4 |
| interp_k | 5 |
| interp_loss_lambda | 1.0 |

## Loss 配置 (基于 Round 4 消融实验最佳结果)
| Loss | 开关 | Lambda |
|------|------|--------|
| dcp_loss | ✅ | 0.5 |
| gw_loss | ✅ | 0.1 |
| rgb_sat_loss | ✅ | 3.0 |
| wb_loss | ✅ | 0.05 |
| depth_smooth | ✅ | 1.0 |

## 输出文件
- 训练日志: \`training.log\`
- Checkpoints: \`chkpnt*.pth\`
- 模型: \`point_cloud/\`
EOF

echo ""
echo "============================================================"
echo "Training with LEARNED Embedding Interpolation"
echo "============================================================"
echo "实验名称: ${EXP_NAME}"
echo "输出目录: ${OUTPUT_PATH}"
echo "时间: $(date +"%Y-%m-%d %H:%M:%S")"
echo "============================================================"
echo ""
echo "Features:"
echo "  - Appearance Embedding: ENABLED"
echo "  - Camera Rotation: ENABLED"
echo "  - Learned Interpolation: ENABLED (attention-based)"
echo "============================================================"
echo ""

python train.py \
    --source_path "$DATASET_PATH" \
    --model_path "$OUTPUT_PATH" \
    --eval \
    --do_seathru \
    --use_physical_model \
    --use_appearance_embedding \
    --use_embed_camera_rotation \
    --embed_dim 32 \
    --zenith_scale 20.0 \
    --azimuth_scale 90.0 \
    --use_learned_interpolation \
    --interp_hidden_dim 64 \
    --interp_num_heads 4 \
    --seed 42 \
    --interp_k 5 \
    --interp_loss_lambda 1.0 \
    --seathru_from_iter 10000 \
    --iterations 30000 \
    --test_iterations 30000 \
    --save_iterations 10000 30000 \
    --checkpoint_iterations 10000 20000 30000 \
    --use_dcp_loss \
    --dcp_loss_lambda 0.5 \
    --use_gw_loss \
    --gw_loss_lambda 0.1 \
    --use_rgb_sat_loss \
    --sat_loss_lambda 3.0 \
    --use_wb_loss \
    --wb_loss_lambda 0.05 \
    --depth_smooth_lambda 1.0 \
    --ip 127.0.0.1 \
    --port 6012 \
    --exp "${EXP_NAME}" \
    2>&1 | tee "$LOG_FILE"

# Extract final results
echo ""
echo "============================================================"
echo "Training completed!"
echo "============================================================"
echo "输出目录: ${OUTPUT_PATH}"
echo "README: ${OUTPUT_PATH}/README.md"
echo "日志: ${LOG_FILE}"
echo ""

# Show final metrics if available
echo "Final Results:"
echo "--------------"
if [ -f "$LOG_FILE" ]; then
    grep -E "SSIM|PSNR|LPIPS" "$LOG_FILE" | tail -6
fi
echo "============================================================"
