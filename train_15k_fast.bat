@echo off
REM Quick training: 15000 iterations with warmup skipped
REM Testing water-splatting inspired speed optimizations

REM Set paths
set DATASET_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao
set OUTPUT_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\02042026\train_15k_fast
set PYTHON_EXE=D:\software\anaconda3\envs\seasplat_py310\python.exe

REM Training parameters
set ITERATIONS=15000
set SEATHRU_FROM_ITER=2000
set BS_AT_LR=0.001

echo ============================================================
echo Fast Training: Physical Model (15k iterations, no warmup)
echo ============================================================
echo Dataset: %DATASET_PATH%
echo Output: %OUTPUT_PATH%
echo Iterations: %ITERATIONS%
echo SeaThru starts at: %SEATHRU_FROM_ITER%
echo.
echo Optimizations:
echo   - Reduced iterations: 30k -^> 15k
echo   - Warmup SKIPPED (save ~3000 iterations)
echo   - All physics losses DISABLED for speed test
echo ============================================================
echo.

%PYTHON_EXE% train.py ^
    --source_path %DATASET_PATH% ^
    --model_path %OUTPUT_PATH% ^
    --eval ^
    --do_seathru ^
    --use_physical_model ^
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
    --exp train_15k_fast

echo.
echo ============================================================
echo Training completed!
echo Check output at: %OUTPUT_PATH%
echo.
echo Compare PSNR/SSIM with train_30k results to verify quality
echo ============================================================
pause
