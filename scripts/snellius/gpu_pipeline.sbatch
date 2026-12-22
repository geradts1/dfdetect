#!/bin/bash
# Step 2 (1 GPU): Chatterbox clones (test + training), robustness tests of the original model,
# fine-tuning, the same tests for the fine-tuned model, and a float16 delta export of the new weights.
#SBATCH --job-name=dfd-gpu
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=10:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
WORK=${WORK:-$HOME/dfdetect-work}; cd $WORK/dfdetect
module purge; module load 2024 Python/3.12.3-GCCcore-13.3.0 SoX/14.4.2-GCCcore-13.3.0
export HF_HOME=$WORK/hf_cache OMP_NUM_THREADS=18 PYTHONUNBUFFERED=1
export DFDETECT_FFMPEG=$($WORK/venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
N_CLONE=${N_CLONE:-600}; RUN=$WORK/runs/dfarena_robust; T=$WORK/tests; mkdir -p $RUN $T
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# 1. Chatterbox: 15 test clones and N_CLONE training clones
[ -f $WORK/nltest/fake/chatterbox_clone_14.wav ] || $WORK/cbenv/bin/python validation/build_nl_testset.py --out $WORK/nltest --chatterbox --device cuda
[ -f $WORK/audio_data/chatterbox/clone_$((N_CLONE-1)).wav ] || $WORK/cbenv/bin/python scripts/snellius/run_chatterbox.py --out $WORK/audio_data --n $N_CLONE
source $WORK/venv/bin/activate
python validation/make_items.py nl --data $WORK/nltest --out $WORK/nl_items.csv
# 2. tests with the original model
python validation/robust_eval.py --list $WORK/nl_items.csv --out $T/nl_base.csv --device cuda
[ -f $WORK/mlaad_items.csv ] && python validation/robust_eval.py --list $WORK/mlaad_items.csv --out $T/mlaad_base.csv --device cuda --conds orig,gsm,noise_10dB,g726 || true
# 3. fine-tuning (as in the Colab runs: Dutch data, augmentation p=0.8)
[ -f $RUN/finetune_log.json ] || python -m dfdetect.finetune audio $WORK/audio_data/train.csv --val $WORK/audio_data/val.csv \
    --out $RUN --device cuda --epochs 6 --bs 32 --lr 1e-5 --p-aug 0.8 --seed 0
# 4. the same tests with the fine-tuned model
python validation/robust_eval.py --list $WORK/nl_items.csv --out $T/nl_robust.csv --device cuda --weights $RUN/pytorch_model.bin
[ -f $WORK/mlaad_items.csv ] && python validation/robust_eval.py --list $WORK/mlaad_items.csv --out $T/mlaad_robust.csv --device cuda --conds orig,gsm,noise_10dB,g726 --weights $RUN/pytorch_model.bin || true
# 5. float16 delta export (only changed tensors, 9 MB parts) + check that it reproduces the scores
python scripts/snellius/export_delta.py --ft $RUN/pytorch_model.bin --out $WORK/export --check-list $WORK/nl_items.csv
echo "pipeline done"
