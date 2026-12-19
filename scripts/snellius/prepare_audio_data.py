"""Build the training/validation set for robust audio fine-tuning (run on Snellius, GPU node).

Real:  FLEURS Dutch train+dev (CC-BY-4.0) + MLAAD-tiny bona fide (M-AILABS en/de).
Fake:  Piper (all nl_NL / nl_BE voices), MMS-TTS nld, Chatterbox Multilingual voice clones of
       FLEURS train speakers (GPU), + MLAAD-tiny fakes (69 systems, en/de) for breadth.
Test:  the FLEURS *test* split is NOT used here; the 19-12-2026 Dutch test set
       (validation/plan.json) stays untouched for the before/after comparison.
Outputs train.csv / val.csv (path,label,group) in --out. Validation = 10 % of FLEURS speakers'
sentences and 2 TTS voices held out completely (leave-voice-out).
"""
import argparse, csv, json, os, random, tarfile, wave
import numpy as np, soundfile as sf
from huggingface_hub import hf_hub_download, list_repo_files

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n-clone", type=int, default=600)
ap.add_argument("--skip-chatterbox", action="store_true"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); random.seed(0); rows = []
def add(p, label, group, split): rows.append({"path": os.path.abspath(p), "label": label, "group": group, "split": split})

# --- real: FLEURS nl train + dev ---
texts, refs = [], []
for sp in ["train", "dev"]:
    tsv = hf_hub_download("google/fleurs", f"data/nl_nl/{sp}.tsv", repo_type="dataset")
    tar = hf_hub_download("google/fleurs", f"data/nl_nl/audio/{sp}.tar.gz", repo_type="dataset")
    d = os.path.join(a.out, "fleurs", sp); os.makedirs(d, exist_ok=True)
    with tarfile.open(tar) as tf: tf.extractall(d, filter="data")
    for r in csv.reader(open(tsv), delimiter="\t"):
        p = next((os.path.join(root, r[1]) for root, _, fs in os.walk(d) if r[1] in fs), None)
        if p:
            add(p, 0, "fleurs_nl", "val" if random.random() < 0.1 else "train"); texts.append(r[2]); refs.append(p)
# --- real + fake: MLAAD-tiny (en/de) ---
for f in list_repo_files("mueller91/MLAAD-tiny", repo_type="dataset"):
    if f.endswith(".wav"):
        p = hf_hub_download("mueller91/MLAAD-tiny", f, repo_type="dataset")
        add(p, 0 if f.startswith("original") else 1, "mlaad_" + f.split("/")[2] if f.startswith("fake") else "mailabs", "train")
# --- fake: Piper (2 voices held out for validation) ---
from piper import PiperVoice
voices = [f[:-5] for f in list_repo_files("rhasspy/piper-voices") if f.startswith("nl/") and f.endswith(".onnx")]
val_voices = set(random.sample(voices, 2)); d = os.path.join(a.out, "piper"); os.makedirs(d, exist_ok=True)
for v in voices:
    pv = PiperVoice.load(hf_hub_download("rhasspy/piper-voices", v + ".onnx")); hf_hub_download("rhasspy/piper-voices", v + ".onnx.json")
    for i, t in enumerate(random.sample(texts, 120)):
        out = os.path.join(d, f"{os.path.basename(v)}_{i}.wav")
        with wave.open(out, "wb") as w: pv.synthesize_wav(t, w)
        add(out, 1, "piper_" + os.path.basename(v), "val" if v in val_voices else "train")
# --- fake: MMS-TTS nld ---
import torch
from transformers import AutoTokenizer, VitsModel
tok = AutoTokenizer.from_pretrained("facebook/mms-tts-nld"); m = VitsModel.from_pretrained("facebook/mms-tts-nld").eval()
d = os.path.join(a.out, "mms"); os.makedirs(d, exist_ok=True)
for i, t in enumerate(random.sample(texts, 400)):
    with torch.no_grad(): w = m(**tok(t.lower(), return_tensors="pt")).waveform[0].numpy()
    out = os.path.join(d, f"mms_{i}.wav"); sf.write(out, w, m.config.sampling_rate); add(out, 1, "mms_nld", "val" if i % 10 == 0 else "train")
json.dump({"texts": texts, "refs": refs}, open(os.path.join(a.out, "clone_plan.json"), "w"))
# --- fake: Chatterbox voice clones (run in the chatterbox venv, see run_chatterbox.py) ---
for sp in ["train", "val"]:
    with open(os.path.join(a.out, f"{sp}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, ["path", "label", "group"]); w.writeheader()
        for r in rows:
            if r["split"] == sp: w.writerow({k: r[k] for k in ["path", "label", "group"]})
print({sp: sum(r["split"] == sp for r in rows) for sp in ["train", "val"]})
