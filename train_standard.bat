@echo off
cd /d E:\3D\NonSeaSplat\Nonsplat-master\seasplat-master
call conda activate seasplat_py310

echo ============================================
echo Standard SeaSplat Training (Original Code)
echo ============================================
echo.

python train.py ^
    -s G:/DATASET/SeathruNeRF_dataset/Curasao ^
    --exp 01262026_original ^
    --do_seathru ^
    --seathru_from_iter 10000 ^
    --eval

echo.
echo ============================================
echo Training complete!
echo ============================================
pause
