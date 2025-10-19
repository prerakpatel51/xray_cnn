#!/bin/bash
#SBATCH --job-name=cnn
#SBATCH --output=/home1/ppatel2025/xray_cnn/logs/cnn_%j.out
#SBATCH --error=/home1/ppatel2025/xray_cnn/logs/cnn_%j.err
#SBATCH --mem=32G
#SBATCH --cpus-per-task=8
#SBATCH --partition=gpu1

# Load conda
source /home1/ppatel2025/miniconda3/etc/profile.d/conda.sh

# Activate environment
conda activate tito_env
cd /home1/ppatel2025/xray_cnn/scripts

python train_cnn.py \
    --batch_size 32 \
    --epochs 50 \
    --lr 0.0001
