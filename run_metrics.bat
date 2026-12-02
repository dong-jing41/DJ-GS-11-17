@echo off
E:
cd E:\3D\NonSeaSplat\Nonsplat-master\seasplat-master
call D:\software\anaconda3\Scripts\activate.bat D:\software\anaconda3\envs\seasplat_py310

python metrics.py -m "G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\01262026\01262026_original" --comparison_dir render
pause
