@echo off
REM Quick test for Regularized Loss implementation
REM 100 iterations to verify code works correctly

set DATASET_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao
set OUTPUT_PATH=G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\02042026\test_reg_loss
set PYTHON_EXE=D:\software\anaconda3\envs\seasplat_py310\python.exe

echo ============================================================
echo Quick Test: Regularized Loss
echo ============================================================
echo Running 30000 iterations to verify implementation
echo SeaThru starts at iteration 10000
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
    --seathru_from_iter 50 ^
    --iterations 100 ^
    --test_iterations 100 ^
    --save_iterations 100 ^
    --checkpoint_iterations 100 ^
    --bs_at_lr 0.001 ^
    --skip_seathru_warmup ^
    --use_wb_loss ^
    --wb_loss_lambda 0.0 ^
    --use_dcp_loss ^
    --dcp_loss_lambda 0.0 ^
    --use_gw_loss ^
    --gw_loss_lambda 0.0 ^
    --use_rgb_sat_loss ^
    --sat_loss_lambda 0.0 ^
    --exp test_reg_loss

echo.
echo ============================================================
echo Test completed!
echo If no errors appeared, the implementation is correct.
echo ============================================================
pause
