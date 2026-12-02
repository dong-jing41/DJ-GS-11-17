@echo off
REM Training script for physical model to 50000 iterations
REM Continues from 01182026 checkpoint (30000 iterations, best results)

set DATASET=G:/DATASET/SeathruNeRF_dataset/Curasao
set CHECKPOINT=%DATASET%/experiments/01182026/test/chkpnt30000.pth
set OUTPUT=%DATASET%/experiments/physical_50k/test

echo ============================================
echo Physical Model Training: 30000 -> 50000
echo ============================================
echo Dataset: %DATASET%
echo Checkpoint: %CHECKPOINT%
echo Output: %OUTPUT%
echo ============================================

conda activate seasplat_py310

python train.py ^
    -s %DATASET% ^
    -m %OUTPUT% ^
    --iterations 50000 ^
    --test_iterations 35000 40000 45000 50000 ^
    --save_iterations 35000 40000 45000 50000 ^
    --checkpoint_iterations 35000 40000 45000 50000 ^
    --start_checkpoint %CHECKPOINT% ^
    --do_seathru ^
    --use_physical_model ^
    --seathru_from_iter 0 ^
    --exp physical_50k

echo ============================================
echo Training complete!
echo Results saved to: %OUTPUT%
echo ============================================
pause
