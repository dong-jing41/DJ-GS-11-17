#!/bin/bash
# Quick test script to verify paths and basic setup
# Usage: bash test_ablation.sh

echo "============================================================"
echo "Testing Ablation Script Setup"
echo "============================================================"

# Dataset paths
DATASET_CURASAO="/root/autodl-tmp/SeathruNeRF_dataset/Curasao"
DATASET_IUI3="/root/autodl-tmp/SeathruNeRF_dataset/IUI3-RedSea"

# Check if datasets exist
echo ""
echo "1. Checking dataset paths..."
for dataset in "$DATASET_CURASAO" "$DATASET_IUI3"; do
    if [ -d "$dataset" ]; then
        echo "   ✅ Found: $dataset"
        # Check for images folder
        if [ -d "$dataset/images" ]; then
            num_images=$(ls -1 "$dataset/images" 2>/dev/null | wc -l)
            echo "      Images: $num_images files"
        else
            echo "   ⚠️  No images/ folder found in $dataset"
        fi
        # Check for sparse folder
        if [ -d "$dataset/sparse/0" ]; then
            echo "      COLMAP data: ✅"
        else
            echo "   ⚠️  No sparse/0/ folder (COLMAP data) in $dataset"
        fi
    else
        echo "   ❌ Not found: $dataset"
    fi
done

# Check GPU availability
echo ""
echo "2. Checking GPU availability..."
if command -v nvidia-smi &> /dev/null; then
    num_gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
    echo "   ✅ Found $num_gpus GPU(s)"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    echo "   ❌ nvidia-smi not found"
fi

# Check Python and dependencies
echo ""
echo "3. Checking Python environment..."
if command -v python &> /dev/null; then
    echo "   ✅ Python: $(python --version)"

    # Check key imports
    python -c "import torch; print(f'   ✅ PyTorch: {torch.__version__}')" 2>/dev/null || echo "   ❌ PyTorch not found"
    python -c "import torch; print(f'   ✅ CUDA available: {torch.cuda.is_available()}')" 2>/dev/null
else
    echo "   ❌ Python not found"
fi

# Quick training test (1 iteration only)
echo ""
echo "4. Quick training test (1 iteration)..."
echo "   This will verify the training script can start."
echo ""
read -p "   Run quick test? (y/N): " run_test

if [ "$run_test" = "y" ] || [ "$run_test" = "Y" ]; then
    TEST_OUTPUT="/tmp/test_ablation_$(date +%s)"
    mkdir -p "$TEST_OUTPUT"

    echo "   Running on Curasao with 1 iteration..."
    CUDA_VISIBLE_DEVICES=0 timeout 120 python train.py \
        --source_path "$DATASET_CURASAO" \
        --model_path "$TEST_OUTPUT" \
        --eval \
        --do_seathru \
        --use_physical_model \
        --iterations 1 \
        --test_iterations 1 \
        --seathru_from_iter 0 \
        2>&1 | head -50

    exit_code=$?
    if [ $exit_code -eq 0 ] || [ $exit_code -eq 124 ]; then
        echo ""
        echo "   ✅ Training script can start successfully!"
    else
        echo ""
        echo "   ❌ Training script failed with exit code $exit_code"
    fi

    # Cleanup
    rm -rf "$TEST_OUTPUT"
fi

echo ""
echo "============================================================"
echo "Test Complete!"
echo "============================================================"
echo ""
echo "If all checks passed, you can run the full ablation with:"
echo "  bash run_full_ablation.sh overnight_v1"
echo ""
