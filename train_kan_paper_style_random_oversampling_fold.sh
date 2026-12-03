#!/bin/bash
#SBATCH --job-name=kan-paper-rand
#SBATCH --partition=rtx3080,v100,a100,work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=3
#SBATCH --time=23:00:00
#SBATCH --output=logs/kan_paper_rand_%j.out
#SBATCH --error=logs/kan_paper_rand_%j.err

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate kan-mimic
cd ~/KAN-MIMIC-publish

FOLD="$1"
if [[ ! "$FOLD" =~ ^[0-4]$ ]]; then
    echo "ERROR: FOLD must be between 0 and 4."
    exit 1
fi

echo "===== PAPER-STYLE KAN WITH RANDOM OVERSAMPLING: FOLD $FOLD ====="
nvidia-smi
python -u src/training/train_kan_paper_style.py \
    --fold "$FOLD" \
    --oversample-random \
    --epochs 100 \
    --patience 15 \
    --cv-epochs 30 \
    --cv-patience 7 \
    --inner-splits 3 \
    --seed 42 \
    --device cuda

echo "===== PAPER-STYLE KAN WITH RANDOM OVERSAMPLING FOLD $FOLD FINISHED ====="
