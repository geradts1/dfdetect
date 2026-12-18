#!/usr/bin/env bash
# Downloads all model weights into ./weights (or $DFDETECT_WEIGHTS) and verifies checksums.
set -euo pipefail
W="${DFDETECT_WEIGHTS:-$(dirname "$0")/../weights}"; mkdir -p "$W/buffalo_l"
# B-Free (GRIP-UNINA, non-profit licence)
curl -L -o "$W/bfree.zip" https://www.grip.unina.it/download/prog/B-Free/weights/BFREE_dino2reg4.zip
echo "f3f53fa647848b16cf81c913f148a198  $W/bfree.zip" | md5sum -c -
(cd "$W" && unzip -o -q bfree.zip && rm bfree.zip)
# RetinaFace det_10g (InsightFace buffalo_l) - same detector as GenD training pipeline
curl -L -o "$W/buffalo_l/det_10g.onnx" https://huggingface.co/datasets/theanhntp/Liblib/resolve/ae4357741af379482690fe3e0f2fa6fd32ba33b4/insightface/models/buffalo_l/det_10g.onnx
# Hugging Face models (pinned by HF revision in every report)
python - <<'PY'
from huggingface_hub import snapshot_download
for r in ["yermandy/GenD_CLIP_L_14", "openai/clip-vit-large-patch14",
          "SpeechAntiSpoofingBenchmarks/DF_Arena_500M_V_1", "facebook/wav2vec2-xls-r-300m",
          "Jack97/CaDet", "timm/vit_large_patch16_dinov3.lvd1689m",   # temporal (CaDet); DINOv3 licence applies
          "facebook/dinov2-small",                                     # ReStraV
          "OwensLab/commfor-model-384"]:                               # Community Forensics
    print(r, snapshot_download(r, allow_patterns=["*.json", "*.txt", "*.safetensors", "*.bin", "*.py", "*.yaml", "*.md"]))
PY
# optional: Wan2.1 VAE for the zero-shot VAE Rhythm phase scan (--rhythm), ~0.5 GB
python -c "from huggingface_hub import snapshot_download as s; print(s('Wan-AI/Wan2.1-T2V-1.3B-Diffusers', allow_patterns=['vae/*','model_index.json']))" || true
sha256sum "$W"/BFREE_dino2reg4/*.pth "$W"/buffalo_l/*.onnx | tee "$W/SHA256SUMS"
