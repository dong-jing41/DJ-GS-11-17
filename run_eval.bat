@echo off
E:
cd E:\3D\NonSeaSplat\Nonsplat-master\seasplat-master
call D:\software\anaconda3\Scripts\activate.bat D:\software\anaconda3\envs\seasplat_py310

python train.py -s "G:\DATASET\SeathruNeRF_dataset\Curasao" --exp 01262026_original --do_seathru --seathru_from_iter 10000 --eval --start_checkpoint "G:\DATASET\SeathruNeRF_dataset\Curasao\experiments\01262026\01262026_original\chkpnt30000.pth"
