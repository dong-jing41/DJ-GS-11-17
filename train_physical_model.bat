@echo off
REM Training script for physical underwater model (TPAMI 2025)

REM Set paths
set DATASET_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao
set OUTPUT_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\physical_model_test
set PYTHON_EXE=D:\software\anaconda3\envs\seasplat_py310\python.exe

REM Training parameters
set ITERATIONS=5000
set SEATHRU_FROM_ITER=1000
set BS_AT_LR=0.001
set WB_LOSS_LAMBDA=0.1

echo ============================================================
echo Training Physical Underwater Model (TPAMI 2025)
echo ============================================================
echo Dataset: %DATASET_PATH%
echo Output: %OUTPUT_PATH%
echo Iterations: %ITERATIONS%
echo SeaThru from iteration: %SEATHRU_FROM_ITER%
echo ============================================================

%PYTHON_EXE% train.py ^
    --source_path %DATASET_PATH% ^
    --model_path %OUTPUT_PATH% ^
    --eval ^
    --do_seathru ^
    --use_physical_model ^
    --seathru_from_iter %SEATHRU_FROM_ITER% ^
    --iterations %ITERATIONS% ^
    --bs_at_lr %BS_AT_LR% ^
    --use_wb_loss ^
    --wb_loss_lambda %WB_LOSS_LAMBDA% ^
    --use_dcp_loss ^
    --dcp_loss_lambda 1.0 ^
    --use_gw_loss ^
    --gw_loss_lambda 0.1 ^
    --use_rgb_sat_loss ^
    --sat_loss_lambda 2.0

echo ============================================================
echo Training completed!
echo Check output at: %OUTPUT_PATH%
echo ============================================================
pause
