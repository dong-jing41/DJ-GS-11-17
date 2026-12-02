@echo off
REM Full training: 30000 iterations with color correction
REM Using per-image color correction (white balance style)

REM Set paths
set DATASET_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao
set OUTPUT_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\02042026\train_30k_color_correction
set PYTHON_EXE=D:\software\anaconda3\envs\seasplat_py310\python.exe

REM Training parameters
set ITERATIONS=30000
set SEATHRU_FROM_ITER=3000
set BS_AT_LR=0.001

echo ============================================================
echo Full Training: Physical Model + Color Correction
echo ============================================================
echo Dataset: %DATASET_PATH%
echo Output: %OUTPUT_PATH%
echo Iterations: %ITERATIONS%
echo SeaThru starts at: %SEATHRU_FROM_ITER%
echo.
echo Color Correction: ENABLED (per-image white balance)
echo ============================================================
echo.

%PYTHON_EXE% train.py ^
    --source_path %DATASET_PATH% ^
    --model_path %OUTPUT_PATH% ^
    --eval ^
    --do_seathru ^
    --use_physical_model ^
    --use_color_correction ^
    --color_correction_lr 0.001 ^
    --color_correction_reg 0.01 ^
    --seathru_from_iter %SEATHRU_FROM_ITER% ^
    --iterations %ITERATIONS% ^
    --test_iterations 30000 ^
    --save_iterations 10000 30000 ^
    --checkpoint_iterations 3000 10000 20000 30000 ^
    --bs_at_lr %BS_AT_LR% ^
    --use_wb_loss ^
    --wb_loss_lambda 0.1 ^
    --use_dcp_loss ^
    --dcp_loss_lambda 1.0 ^
    --use_gw_loss ^
    --gw_loss_lambda 0.1 ^
    --use_rgb_sat_loss ^
    --sat_loss_lambda 2.0 ^
    --exp train_30k_cc

echo.
echo ============================================================
echo Training completed!
echo Check output at: %OUTPUT_PATH%
echo ============================================================
pause
