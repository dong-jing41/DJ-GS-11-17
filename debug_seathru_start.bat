@echo off
REM Debug script: Test seathru startup with 50 iterations
REM Seathru starts at iteration 10

REM Set paths
set DATASET_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao
set OUTPUT_PATH=E:\3d\descattersplat\output\debug_seathru_test
set PYTHON_EXE=D:\software\anaconda3\envs\seasplat_py310\python.exe

REM Debug parameters
set ITERATIONS=50
set SEATHRU_FROM_ITER=10
set BS_AT_LR=0.001

echo ============================================================
echo DEBUG TEST: Seathru Startup Issue
echo ============================================================
echo Dataset: %DATASET_PATH%
echo Output: %OUTPUT_PATH%
echo Total Iterations: %ITERATIONS%
echo SeaThru starts at: iteration %SEATHRU_FROM_ITER%
echo ============================================================
echo.
echo This will help identify where the training gets stuck.
echo Watch for output after iteration %SEATHRU_FROM_ITER%...
echo ============================================================
echo.
echo Using --skip_seathru_warmup to bypass 3000-iteration warmup
echo ============================================================
echo.

%PYTHON_EXE% train.py ^
    --source_path %DATASET_PATH% ^
    --model_path %OUTPUT_PATH% ^
    --eval ^
    --do_seathru ^
    --use_physical_model ^
    --use_appearance_embedding ^
    --use_embed_camera_rotation ^
    --embed_dim 32 ^
    --zenith_scale 20.0 ^
    --azimuth_scale 90.0 ^
    --seathru_from_iter %SEATHRU_FROM_ITER% ^
    --iterations %ITERATIONS% ^
    --test_iterations 20 50 ^
    --save_iterations 50 ^
    --checkpoint_iterations 50 ^
    --bs_at_lr %BS_AT_LR% ^
    --use_wb_loss ^
    --wb_loss_lambda 0.1 ^
    --use_dcp_loss ^
    --dcp_loss_lambda 1.0 ^
    --skip_seathru_warmup

echo.
echo ============================================================
echo Test completed!
echo ============================================================
pause
