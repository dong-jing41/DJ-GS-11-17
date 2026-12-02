@echo off
REM Water-Splatting Style Training
REM Using Regularized L2 + Regularized D-SSIM Loss
REM 15k iterations, no warmup, simplified losses

REM Set paths
set DATASET_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao
set OUTPUT_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\02042026\train_15k_water_splatting_style
set PYTHON_EXE=D:\software\anaconda3\envs\seasplat_py310\python.exe

REM Training parameters
set ITERATIONS=15000
set SEATHRU_FROM_ITER=2000
set BS_AT_LR=0.001

echo ============================================================
echo Water-Splatting Style Training
echo ============================================================
echo Dataset: %DATASET_PATH%
echo Output: %OUTPUT_PATH%
echo Iterations: %ITERATIONS%
echo SeaThru starts at: %SEATHRU_FROM_ITER%
echo.
echo Key Features:
echo   - Regularized L2 Loss (for HDR/low-light)
echo   - Regularized D-SSIM Loss (Water-Splatting paper)
echo   - No warmup loops (skip_seathru_warmup)
echo   - All physics losses DISABLED (test baseline)
echo   - 15k iterations (vs 30k)
echo ============================================================
echo.

%PYTHON_EXE% train.py ^
    --source_path %DATASET_PATH% ^
    --model_path %OUTPUT_PATH% ^
    --eval ^
    --do_seathru ^
    --use_physical_model ^
    --use_regularized_loss ^
    --use_reg_l2 ^
    --use_reg_dssim ^
    --reg_loss_epsilon 0.001 ^
    --seathru_from_iter %SEATHRU_FROM_ITER% ^
    --iterations %ITERATIONS% ^
    --test_iterations 15000 ^
    --save_iterations 5000 10000 15000 ^
    --checkpoint_iterations 2000 5000 10000 15000 ^
    --bs_at_lr %BS_AT_LR% ^
    --skip_seathru_warmup ^
    --use_wb_loss ^
    --wb_loss_lambda 0.0 ^
    --use_dcp_loss ^
    --dcp_loss_lambda 0.0 ^
    --use_gw_loss ^
    --gw_loss_lambda 0.0 ^
    --use_rgb_sat_loss ^
    --sat_loss_lambda 0.0 ^
    --exp train_15k_ws_style

echo.
echo ============================================================
echo Training completed!
echo Check output at: %OUTPUT_PATH%
echo.
echo Expected improvements:
echo   - SSIM should increase by 0.01-0.02 compared to baseline
echo   - Better detail preservation in dark regions
echo   - Faster training (no warmup, half iterations)
echo ============================================================
pause
