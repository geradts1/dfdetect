#!/bin/bash
# Robust audio fine-tuning of DF Arena on Snellius (SURF). Check partition/modules with:
#   sinfo -s ; module avail 2>&1 | grep -i -E "^2024|^2025|Python/3"
#SBATCH --job-name=dfdetect-audio
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
module purge; module load 2024; module load Python/3.12.3-GCCcore-13.3.0
WORK=${WORK:-$HOME/dfdetect-work}; DATA=$WORK/audio_data; RUN=$WORK/runs/dfarena_robust_$(date +%Y%m%d_%H%M)
source $WORK/venv/bin/activate
export HF_HOME=$WORK/hf_cache DFDETECT_WEIGHTS=$WORK/weights
mkdir -p $RUN
cd $WORK/dfdetect
python -m dfdetect.finetune audio $DATA/train.csv --val $DATA/val.csv --out $RUN \
    --device cuda --epochs 6 --bs 32 --lr 1e-5 --p-aug 0.8 --seed 0
# before/after on the untouched Dutch test set (clean, GSM, Opus, noise+reverb, noise+reverb+GSM)
python validation/nl_eval.py --data $WORK/nltest --weights $RUN/pytorch_model.bin --out $RUN/nl_after.csv --device cuda || true
echo "done: $RUN"
