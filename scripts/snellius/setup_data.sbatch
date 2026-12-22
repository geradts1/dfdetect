#!/bin/bash
# Step 1 (CPU, partition staging): environments, model downloads, Dutch test set (Piper/MMS part),
# training data (FLEURS, Piper, MMS; Dutch only) and the MLAAD test sample.
#SBATCH --job-name=dfd-setup
#SBATCH --partition=staging
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
WORK=${WORK:-$HOME/dfdetect-work}; cd $WORK
module purge; module load 2024 Python/3.12.3-GCCcore-13.3.0 SoX/14.4.2-GCCcore-13.3.0
export HF_HOME=$WORK/hf_cache PIP_CACHE_DIR=$WORK/pip_cache OMP_NUM_THREADS=16
[ -d dfdetect ] && (cd dfdetect && git pull -q) || git clone -q https://github.com/geradts1/dfdetect.git
if [ ! -x venv/bin/python ]; then python -m venv venv; fi
venv/bin/pip -q install -U pip
venv/bin/pip -q install -e dfdetect piper-tts "imageio-ffmpeg==0.6.0" scikit-learn  # 0.6.0 bundles ffmpeg 7.0.2 with libspeex, libopus, AMR
if [ ! -x cbenv/bin/python ]; then python -m venv cbenv; fi
cbenv/bin/pip -q install -U pip
cbenv/bin/pip -q install chatterbox-tts imageio-ffmpeg "setuptools<81" pyyaml
source venv/bin/activate
export DFDETECT_FFMPEG=$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
$DFDETECT_FFMPEG -hide_banner -encoders 2>/dev/null | grep -E "libopus|libspeex|g722|g726|libmp3lame" | cut -c1-40
python -c "
import numpy as np; from dfdetect.augment import codec
x = np.random.default_rng(0).normal(size=32000).astype('float32') * 0.1
for c in ['gsm', 'opus', 'mp3', 'aac', 'mulaw']:
    y = codec(x, c); print(c, 'ok' if not np.array_equal(y[:len(x)], 0.9 * x / np.abs(x).max()) else 'NOT APPLIED')"
python - <<'PY'
from huggingface_hub import snapshot_download
for r in ["SpeechAntiSpoofingBenchmarks/DF_Arena_500M_V_1", "facebook/wav2vec2-xls-r-300m", "facebook/mms-tts-nld", "ResembleAI/chatterbox"]:
    print(r, snapshot_download(r))
PY
cd dfdetect
[ -f $WORK/nltest/fake/mms_nld_14.wav ] || python validation/build_nl_testset.py --out $WORK/nltest
[ -f $WORK/audio_data/train.csv ] || python scripts/snellius/prepare_audio_data.py --out $WORK/audio_data --no-mlaad
[ -f $WORK/mlaad_items.csv ] || python validation/make_items.py mlaad --out $WORK/mlaad_items.csv || echo "MLAAD sample failed (test skipped)"
echo "setup done"
