#!/bin/bash
# Ablation study R6 - runs experiments on 2 GPUs in parallel (single scene)
# Usage: bash run_ablation.sh [description]
# Example: bash run_ablation.sh round6_curasao

# ============================================================
# Configuration
# ============================================================
DATASET_PATH="/root/autodl-tmp/SeathruNeRF_dataset/Curasao"
ITERATIONS=30000
SEATHRU_FROM=5000

# Get experiment name from command line or prompt
if [ -n "$1" ]; then
    EXP_NAME="$1"
else
    echo "请输入实验名称 (用于文件夹命名):"
    read -r EXP_NAME
fi

if [ -z "$EXP_NAME" ]; then
    EXP_NAME="ablation_$(date +%Y%m%d_%H%M%S)"
fi

# Sanitize folder name
EXP_NAME=$(echo "$EXP_NAME" | tr ' ' '_' | tr -cd '[:alnum:]_-')

BASE_OUTPUT="${DATASET_PATH}/experiments/${EXP_NAME}"

# Check if folder already exists
if [ -d "$BASE_OUTPUT" ]; then
    echo "警告: 文件夹已存在: ${BASE_OUTPUT}"
    echo "是否覆盖? (y/N):"
    read -r CONFIRM
    if [ "$CONFIRM" != "y" ] && [ "$CONFIRM" != "Y" ]; then
        echo "已取消"
        exit 1
    fi
fi

# ============================================================
# Common parameters (R6: updated from R5 results)
# ============================================================
COMMON_PARAMS="--eval \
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
    --interp_k 5 \
    --interp_loss_lambda 0.5 \
    --seed 42 \
    --seathru_from_iter ${SEATHRU_FROM} \
    --iterations ${ITERATIONS} \
    --test_iterations ${ITERATIONS} \
    --save_iterations 10000 ${ITERATIONS} \
    --checkpoint_iterations 10000 20000 ${ITERATIONS}"

# R6 best config from R5
BEST="--use_dcp_loss --dcp_loss_lambda 0.5 --use_gw_loss --gw_loss_lambda 0.05 --use_rgb_sat_loss --sat_loss_lambda 3.0 --use_wb_loss --wb_loss_lambda 0.05 --depth_smooth_lambda 1.0"

# Create output directory
mkdir -p "$BASE_OUTPUT"

# Save experiment info to README
cat > "${BASE_OUTPUT}/README.md" << EOF
# 消融实验 R6 - ${EXP_NAME}

**时间**: $(date +"%Y-%m-%d %H:%M:%S")
**数据集**: ${DATASET_PATH}
**基线**: R5 best = seathru_from=5000, interp_loss=0.5, gw=0.05
                  + R4 best = sat=3.0, dcp=0.5, wb=0.05, depth_smooth=1.0

## Round 6: 高优先级参数消融
| 实验 | 测试参数 | 默认值 |
|------|----------|--------|
| exp01_baseline_r6 | R5最佳配置 (对照) | — |
| exp02_dssim_015 | lambda_dssim=0.15 | 0.2 |
| exp03_dssim_025 | lambda_dssim=0.25 | 0.2 |
| exp04_dssim_030 | lambda_dssim=0.3 | 0.2 |
| exp05_depth_smooth_05 | depth_smooth=0.5 | 1.0 |
| exp06_depth_smooth_15 | depth_smooth=1.5 | 1.0 |
| exp07_sh1 | sh_degree=1 | 0 |
| exp08_sh2 | sh_degree=2 | 0 |
| exp09_iter_40k | iterations=40000 | 30000 |
| exp10_embed_16 | embed_dim=16 | 32 |
| exp11_embed_64 | embed_dim=64 | 32 |
| exp12_zenith_10 | zenith_scale=10 | 20 |
| exp13_zenith_40 | zenith_scale=40 | 20 |
| exp14_azimuth_45 | azimuth_scale=45 | 90 |
| exp15_azimuth_180 | azimuth_scale=180 | 90 |
| exp16_bs_scale_3 | bs_scale=3.0 | 5.0 |

## 结果
\`\`\`bash
python compare_results.py ${BASE_OUTPUT}
\`\`\`
EOF

echo ""
echo "============================================================"
echo "消融实验 R6 开始"
echo "============================================================"
echo "实验名称: ${EXP_NAME}"
echo "输出目录: ${BASE_OUTPUT}"
echo "时间: $(date +"%Y-%m-%d %H:%M:%S")"
echo "16 experiments, 8 rounds (2 GPUs)"
echo "============================================================"
echo ""

# Function to run experiment
run_exp() {
    local gpu=$1
    local exp_name=$2
    local extra_params=$3

    echo "=========================================="
    echo "[GPU ${gpu}] Starting: ${exp_name}"
    echo "=========================================="

    CUDA_VISIBLE_DEVICES=${gpu} python train.py \
        --source_path "$DATASET_PATH" \
        --model_path "${BASE_OUTPUT}/${exp_name}" \
        ${COMMON_PARAMS} \
        ${extra_params} \
        --ip 127.0.0.1 \
        --port $((6010 + gpu)) \
        2>&1 | tee "${BASE_OUTPUT}/${exp_name}.log"

    echo "[GPU ${gpu}] Finished: ${exp_name}"
}

# ============================================================
# Experiment definitions (Round 6a - 8 experiments)
# ============================================================

EXP1_NAME="exp01_baseline_r6"
EXP1_PARAMS="$BEST"

EXP2_NAME="exp02_dssim_015"
EXP2_PARAMS="$BEST --lambda_dssim 0.15"

EXP3_NAME="exp03_dssim_030"
EXP3_PARAMS="$BEST --lambda_dssim 0.3"

EXP4_NAME="exp04_depth_smooth_05"
EXP4_PARAMS="$BEST --depth_smooth_lambda 0.5"

EXP5_NAME="exp05_depth_smooth_15"
EXP5_PARAMS="$BEST --depth_smooth_lambda 1.5"

EXP6_NAME="exp06_sh1"
EXP6_PARAMS="$BEST --sh_degree 1"

EXP7_NAME="exp07_sh2"
EXP7_PARAMS="$BEST --sh_degree 2"

EXP8_NAME="exp08_iter_40k"
EXP8_PARAMS="$BEST --iterations 40000 --test_iterations 40000 --save_iterations 10000 40000 --checkpoint_iterations 10000 20000 40000 --position_lr_max_steps 40000"

# ============================================================
# Run experiments in parallel (2 GPUs), 4 rounds
# ============================================================

echo "============================================================"
echo "Starting R6a Ablation"
echo "Dataset: ${DATASET_PATH}"
echo "Output: ${BASE_OUTPUT}"
echo "============================================================"

# Round 1: exp01 + exp02
run_exp 0 "$EXP1_NAME" "$EXP1_PARAMS" &
run_exp 1 "$EXP2_NAME" "$EXP2_PARAMS" &
wait

# Round 2: exp03 + exp04
run_exp 0 "$EXP3_NAME" "$EXP3_PARAMS" &
run_exp 1 "$EXP4_NAME" "$EXP4_PARAMS" &
wait

# Round 3: exp05 + exp06
run_exp 0 "$EXP5_NAME" "$EXP5_PARAMS" &
run_exp 1 "$EXP6_NAME" "$EXP6_PARAMS" &
wait

# Round 4: exp07 + exp08 (注意: 40k 耗时更长)
run_exp 0 "$EXP7_NAME" "$EXP7_PARAMS" &
run_exp 1 "$EXP8_NAME" "$EXP8_PARAMS" &
wait

echo ""
echo "============================================================"
echo "All experiments completed!"
echo "============================================================"

# Collect results
echo ""
echo "Results Summary:"
echo "----------------"
for exp_dir in ${BASE_OUTPUT}/exp*/; do
    exp_name=$(basename "$exp_dir")
    log_file="${BASE_OUTPUT}/${exp_name}.log"
    if [ -f "$log_file" ]; then
        echo ""
        echo "=== ${exp_name} ==="
        grep -E "SSIM|PSNR|LPIPS" "$log_file" | tail -10
    fi
done

# Generate detailed report
echo ""
echo "============================================================"
echo "Generating detailed report..."
echo "============================================================"
python compare_results.py "${BASE_OUTPUT}"

echo ""
echo "============================================================"
echo "实验完成!"
echo "============================================================"
echo "输出目录: ${BASE_OUTPUT}"
echo "报告文件: ${BASE_OUTPUT}/ABLATION_REPORT.md"
echo "============================================================"
