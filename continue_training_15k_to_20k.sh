#!/bin/bash
# Continue training from 15000 iterations to 20000 iterations

# Activate conda environment
source D:/software/anaconda3/etc/profile.d/conda.sh
conda activate seasplat_py310

# Run training from checkpoint
python train.py \
  --source_path "G:/DATASET/SeathruNeRF_dataset/Curasao" \
  --model_path "G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01182026/test_15k_to_20k" \
  --start_checkpoint "G:/DATASET/SeathruNeRF_dataset/Curasao/experiments/01182026/test/chkpnt15000.pth" \
  --iterations 20000 \
  --test_iterations 16000 17000 18000 19000 20000 \
  --save_iterations 16000 17000 18000 19000 20000 \
  --checkpoint_iterations 16000 17000 18000 19000 20000 \
  --eval

echo "Training from 15k to 20k completed!"
