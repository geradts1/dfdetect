"""Rebuild the 19-12-2026 Dutch test set from validation/plan.json (same real files, sentences,
Piper voices and cloning references) so that it can be used on Colab / Snellius.

  python validation/build_nl_testset.py --out DIR               # real FLEURS test + Piper + MMS
  <chatterbox-venv>/bin/python validation/build_nl_testset.py --out DIR --chatterbox --device cuda

Layout: DIR/plan.json, DIR/real_raw/test/*.wav, DIR/fake/*.wav  (as nl_eval.py expects).
Chatterbox output is stochastic, so regenerated clones differ from the originals; the 'before'
numbers are therefore always recomputed on the rebuilt set.
"""
import sys
import argparse, json, os, shutil, tarfile, wave

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--chatterbox", action="store_true")
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
plan = json.load(open(os.path.join(HERE, "plan.json")))
os.makedirs(os.path.join(a.out, "fake"), exist_ok=True)
shutil.copy(os.path.join(HERE, "plan.json"), os.path.join(a.out, "plan.json"))
real_dir = os.path.join(a.out, "real_raw", "test")

if a.chatterbox:
    import torchaudio as ta
    sys.path.insert(0, HERE); from _perth_fix import ensure_perth; ensure_perth()
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    m = ChatterboxMultilingualTTS.from_pretrained(device=a.device)
    for i in range(15):
        out = os.path.join(a.out, "fake", f"chatterbox_clone_{i}.wav")
        if not os.path.exists(out):
            wav = m.generate(plan["texts"][40 + i], language_id="nl", audio_prompt_path=os.path.join(real_dir, plan["refs"][i]))
            ta.save(out, wav, m.sr)
    print("chatterbox clones ready")
    raise SystemExit

from huggingface_hub import hf_hub_download
if not os.path.isdir(real_dir):
    tar = hf_hub_download("google/fleurs", "data/nl_nl/audio/test.tar.gz", repo_type="dataset")
    with tarfile.open(tar) as tf:
        tf.extractall(os.path.join(a.out, "real_raw"), filter="data")
import torch
import torch.jit as _j
_j.script = getattr(_j, "script", None) or (lambda f: f)
import soundfile as sf
from piper import PiperVoice
voices = ["nl/nl_NL/mls/medium/nl_NL-mls-medium", "nl/nl_NL/pim/medium/nl_NL-pim-medium",
          "nl/nl_BE/nathalie/medium/nl_BE-nathalie-medium", "nl/nl_BE/rdh/medium/nl_BE-rdh-medium"]
k = 0
for v in voices:
    hf_hub_download("rhasspy/piper-voices", v + ".onnx.json")
    pv = PiperVoice.load(hf_hub_download("rhasspy/piper-voices", v + ".onnx"))
    for t in plan["texts"][k:k + 5]:
        out = os.path.join(a.out, "fake", f"piper_{v.split('/')[2]}_{k}.wav")
        with wave.open(out, "wb") as w:
            pv.synthesize_wav(t, w)
        k += 1
from transformers import AutoTokenizer, VitsModel
tok = AutoTokenizer.from_pretrained("facebook/mms-tts-nld")
m = VitsModel.from_pretrained("facebook/mms-tts-nld")
for i, t in enumerate(plan["texts"][20:35]):
    with torch.no_grad():
        w = m(**tok(t.lower(), return_tensors="pt")).waveform[0].numpy()
    sf.write(os.path.join(a.out, "fake", f"mms_nld_{i}.wav"), w, m.config.sampling_rate)
missing = [f for f in plan["real"] if not os.path.exists(os.path.join(real_dir, f))]
print("real:", len(plan["real"]) - len(missing), "missing:", len(missing), "| fake:", len(os.listdir(os.path.join(a.out, "fake"))))
