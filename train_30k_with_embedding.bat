@echo off
REM Full training: 30000 iterations with appearance embedding
REM Using default warmup mode (3000-iteration warmup at seathru start)

REM Set paths
set DATASET_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao
set OUTPUT_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\02042026\train_30k_embedding
set PYTHON_EXE=D:\software\anaconda3\envs\seasplat_py310\python.exe

REM Training parameters
set ITERATIONS=30000
set SEATHRU_FROM_ITER=10000
set BS_AT_LR=0.001
set WB_LOSS_LAMBDA=0.1

echo ============================================================
echo Full Training: Physical Model + Appearance Embedding
echo ============================================================
echo Dataset: %DATASET_PATH%
echo Output: %OUTPUT_PATH%
echo Iterations: %ITERATIONS%
echo SeaThru starts at: %SEATHRU_FROM_ITER%
echo.
echo Note: Using default warmup mode (recommended for full training)
echo       Will run 3000-iteration warmup at iteration %SEATHRU_FROM_ITER%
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
    --test_iterations 30000 ^
    --save_iterations 10000 30000 ^
    --exp train_30k_embedding

echo.
echo ============================================================
echo Training completed!
echo Check output at: %OUTPUT_PATH%
echo ============================================================
pause
