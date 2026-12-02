#!/bin/bash
# Full ablation study R6a - 4 scenes, 8 experiments
# Round-robin: each round runs 1 experiment across all 4 scenes (2 at a time)
#
# R6a New Best = R5 best: seathru_from=5000, interp_loss=0.5, gw=0.05
# Tests: dssim, depth_smooth, sh_degree, iterations
#
# Usage:
#   bash run_full_ablation.sh round6a
#
# 查看进度:
#   tail -f <output_dir>/*.log

# ============================================================
# Configuration
# ============================================================
DATASET_CURASAO="/root/autodl-tmp/SeathruNeRF_dataset/Curasao"
DATASET_IUI3="/root/autodl-tmp/SeathruNeRF_dataset/IUI3-RedSea"
DATASET_JAPANESE="/root/autodl-tmp/SeathruNeRF_dataset/JapaneseGradens-RedSea"
DATASET_PANAMA="/root/autodl-tmp/SeathruNeRF_dataset/Panama"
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
    EXP_NAME="full_ablation_$(date +%Y%m%d_%H%M%S)"
fi

# Sanitize folder name
EXP_NAME=$(echo "$EXP_NAME" | tr ' ' '_' | tr -cd '[:alnum:]_-')

BASE_OUTPUT_CURASAO="${DATASET_CURASAO}/experiments/${EXP_NAME}"
BASE_OUTPUT_IUI3="${DATASET_IUI3}/experiments/${EXP_NAME}"
BASE_OUTPUT_JAPANESE="${DATASET_JAPANESE}/experiments/${EXP_NAME}"
BASE_OUTPUT_PANAMA="${DATASET_PANAMA}/experiments/${EXP_NAME}"

# Check if folders already exist
for dir in "$BASE_OUTPUT_CURASAO" "$BASE_OUTPUT_IUI3" "$BASE_OUTPUT_JAPANESE" "$BASE_OUTPUT_PANAMA"; do
    if [ -d "$dir" ]; then
        echo "警告: 文件夹已存在: ${dir}"
        echo "是否覆盖? (y/N):"
        read -r CONFIRM
        if [ "$CONFIRM" != "y" ] && [ "$CONFIRM" != "Y" ]; then
            echo "已取消"
            exit 1
        fi
    fi
done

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

# R6 best config from R5: seathru_from=5000, interp_loss=0.5, gw=0.05
BEST="--use_dcp_loss --dcp_loss_lambda 0.5 --use_gw_loss --gw_loss_lambda 0.05 --use_rgb_sat_loss --sat_loss_lambda 3.0 --use_wb_loss --wb_loss_lambda 0.05 --depth_smooth_lambda 1.0"

# Create output directories
mkdir -p "$BASE_OUTPUT_CURASAO"
mkdir -p "$BASE_OUTPUT_IUI3"
mkdir -p "$BASE_OUTPUT_JAPANESE"
mkdir -p "$BASE_OUTPUT_PANAMA"

# ============================================================
# Generate README
# ============================================================
for out_dir in "$BASE_OUTPUT_CURASAO" "$BASE_OUTPUT_IUI3" "$BASE_OUTPUT_JAPANESE" "$BASE_OUTPUT_PANAMA"; do
cat > "${out_dir}/README.md" << EOF
# 消融实验 R6a - ${EXP_NAME} ($(basename $(dirname $(dirname ${out_dir}))))

**时间**: $(date +"%Y-%m-%d %H:%M:%S")
**基线**: R5 best = seathru_from=5000, interp_loss=0.5, gw=0.05
                  + R4 best = sat=3.0, dcp=0.5, wb=0.05, depth_smooth=1.0

## Round 6a: 高优先级参数消融 (四场景对比)
| 实验 | 测试参数 | 默认值 |
|------|----------|--------|
| exp01_baseline_r6 | R5最佳配置 (对照) | — |
| exp02_dssim_015 | lambda_dssim=0.15 | 0.2 |
| exp03_dssim_030 | lambda_dssim=0.3 | 0.2 |
| exp04_depth_smooth_05 | depth_smooth=0.5 | 1.0 |
| exp05_depth_smooth_15 | depth_smooth=1.5 | 1.0 |
| exp06_sh1 | sh_degree=1 | 0 |
| exp07_sh2 | sh_degree=2 | 0 |
| exp08_iter_40k | iterations=40000 | 30000 |
EOF
done

echo ""
echo "============================================================"
echo "Full Ablation Study R6a - 4 Scenes"
echo "============================================================"
echo "实验名称: ${EXP_NAME}"
echo "Curasao:           ${BASE_OUTPUT_CURASAO}"
echo "IUI3-RedSea:       ${BASE_OUTPUT_IUI3}"
echo "JapaneseGardens:   ${BASE_OUTPUT_JAPANESE}"
echo "Panama:            ${BASE_OUTPUT_PANAMA}"
echo "时间: $(date +"%Y-%m-%d %H:%M:%S")"
echo "8 experiments × 4 scenes = 32 runs, 16 parallel rounds"
echo "============================================================"
echo ""

# ============================================================
# Function to run experiment - SAME structure as run_ablation.sh
# ============================================================
run_exp() {
    local gpu=$1
    local dataset_path=$2
    local output_dir=$3
    local exp_name=$4
    local extra_params=$5

    echo "=========================================="
    echo "[GPU ${gpu}] Starting: ${exp_name} ($(basename ${dataset_path}))"
    echo "=========================================="

    CUDA_VISIBLE_DEVICES=${gpu} python train.py \
        --source_path "$dataset_path" \
        --model_path "${output_dir}/${exp_name}" \
        ${COMMON_PARAMS} \
        ${extra_params} \
        --ip 127.0.0.1 \
        --port $((6010 + gpu)) \
        2>&1 | tee "${output_dir}/${exp_name}.log"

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
# Run: 8 experiments × 4 scenes, 2 GPUs
# Each experiment: GPU0 + GPU1 run 2 scenes, then swap to remaining 2
# 8 experiments × 2 sub-rounds = 16 rounds total
# ============================================================

run_one_exp() {
    local exp_name=$1
    local exp_params=$2
    local round_num=$3

    echo "============================================================"
    echo "Experiment ${round_num}/8: ${exp_name} — Curasao + IUI3"
    echo "============================================================"
    run_exp 0 "$DATASET_CURASAO"  "$BASE_OUTPUT_CURASAO"  "$exp_name" "$exp_params" &
    run_exp 1 "$DATASET_IUI3"     "$BASE_OUTPUT_IUI3"     "$exp_name" "$exp_params" &
    wait

    echo "============================================================"
    echo "Experiment ${round_num}/8: ${exp_name} — Japanese + Panama"
    echo "============================================================"
    run_exp 0 "$DATASET_JAPANESE" "$BASE_OUTPUT_JAPANESE" "$exp_name" "$exp_params" &
    run_exp 1 "$DATASET_PANAMA"   "$BASE_OUTPUT_PANAMA"   "$exp_name" "$exp_params" &
    wait
}

run_one_exp "$EXP1_NAME" "$EXP1_PARAMS" 1
run_one_exp "$EXP2_NAME" "$EXP2_PARAMS" 2
run_one_exp "$EXP3_NAME" "$EXP3_PARAMS" 3
run_one_exp "$EXP4_NAME" "$EXP4_PARAMS" 4
run_one_exp "$EXP5_NAME" "$EXP5_PARAMS" 5
run_one_exp "$EXP6_NAME" "$EXP6_PARAMS" 6
run_one_exp "$EXP7_NAME" "$EXP7_PARAMS" 7
run_one_exp "$EXP8_NAME" "$EXP8_PARAMS" 8

# ============================================================
# Generate reports
# ============================================================
echo ""
echo "============================================================"
echo "Generating reports..."
echo "============================================================"
python compare_results.py "$BASE_OUTPUT_CURASAO" || true
python compare_results.py "$BASE_OUTPUT_IUI3" || true
python compare_results.py "$BASE_OUTPUT_JAPANESE" || true
python compare_results.py "$BASE_OUTPUT_PANAMA" || true

# Cross-scene summary (4 scenes)
python compare_results.py "$BASE_OUTPUT_CURASAO" "$BASE_OUTPUT_IUI3" "$BASE_OUTPUT_JAPANESE" "$BASE_OUTPUT_PANAMA" || true

echo ""
echo "============================================================"
echo "ALL EXPERIMENTS COMPLETED!"
echo "完成时间: $(date +"%Y-%m-%d %H:%M:%S")"
echo ""
echo "Curasao:         ${BASE_OUTPUT_CURASAO}/ABLATION_REPORT.md"
echo "IUI3-RedSea:     ${BASE_OUTPUT_IUI3}/ABLATION_REPORT.md"
echo "JapaneseGardens: ${BASE_OUTPUT_JAPANESE}/ABLATION_REPORT.md"
echo "Panama:          ${BASE_OUTPUT_PANAMA}/ABLATION_REPORT.md"
echo "Cross-scene:     ${BASE_OUTPUT_CURASAO}/CROSS_SCENE_REPORT.md"
echo "============================================================"
