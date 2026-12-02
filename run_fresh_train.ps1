Set-Location E:\3D\NonSeaSplat\Nonsplat-master\seasplat-master
& D:\software\anaconda3\Scripts\activate.bat D:\software\anaconda3\envs\seasplat_py310
& D:\software\anaconda3\envs\seasplat_py310\python.exe train.py -s "G:\DATASET\SeathruNeRF_dataset\Curasao" --exp fresh_start_test --do_seathru --seathru_from_iter 10000 --eval
