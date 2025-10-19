#!/bin/bash
#SBATCH --job-name=resnet34_mamba
#SBATCH --output=/home1/ppatel2025/xray_cnn/logs/pretrained_cnn_mamba_%j.out
#SBATCH --error=/home1/ppatel2025/xray_cnn/logs/pretrained_cnn_mamba_%j.err
#SBATCH --mem=128G
#SBATCH --partition=gpu1

# Load conda
source /home1/ppatel2025/miniconda3/etc/profile.d/conda.sh

# Activate environment
conda activate vision_mamba
cd /home1/ppatel2025/xray_cnn/scripts

python train_pretrained_cnn_mamba.py \
    --batch_size 32 \
    --epochs 50 \
    --lr 0.0001
