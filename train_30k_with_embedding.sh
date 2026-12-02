#!/bin/bash

DATASET_PATH="/root/autodl-tmp/SeathruNeRF_dataset/Curasao"
OUTPUT_PATH="/root/autodl-tmp/SeathruNeRF_dataset/Curasao/experiments/02052026/train_30k_embedding"
LOG_FILE="${OUTPUT_PATH}/training.log"

mkdir -p $OUTPUT_PATH
pkill -f train.py
sleep 2

echo "============================================================"
echo "Starting training..."
echo "============================================================"

nohup python -u train.py \
    --source_path $DATASET_PATH \
    --model_path $OUTPUT_PATH \
    --eval \
    --do_seathru \
    --use_physical_model \
    --use_appearance_embedding \
    --use_embed_camera_rotation \
    --embed_dim 32 \
    --zenith_scale 20.0 \
    --azimuth_scale 90.0 \
    --seathru_from_iter 10000 \
    
    --iterations 30000 \
    --test_iterations 30000 \
    --save_iterations 10000 30000 \
    --exp train_30k_embedding \
    --ip 127.0.0.1 \
    --port 6010 \
    > $LOG_FILE 2>&1 &

PID=$!
sleep 2

if ps -p $PID > /dev/null; then
    echo "✓ Training started with PID: $PID"
    echo "Monitor: tail -f $LOG_FILE"
else
    echo "✗ Failed! Check log:"
    cat $LOG_FILE
fi