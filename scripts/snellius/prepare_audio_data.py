"""Build the training/validation set for robust audio fine-tuning (run on Snellius, GPU node).

Real:  FLEURS Dutch train+dev (CC-BY-4.0) + MLAAD-tiny bona fide (M-AILABS en/de).
Fake:  Piper (all nl_NL / nl_BE voices), MMS-TTS nld, Chatterbox Multilingual voice clones of
       FLEURS train speakers (GPU), + MLAAD-tiny fakes (69 systems, en/de) for breadth.
Test:  the FLEURS *test* split is NOT used here; the 19-12-2026 Dutch test set
       (validation/plan.json) stays untouched for the before/after comparison.
Outputs train.csv / val.csv (path,label,group) in --out. Validation = 10 % of FLEURS clips, 10 % of
MMS/Chatterbox clips and 1 Piper voice held out completely (leave-voice-out). Test-set Piper
speakers (mls, pim, nathalie, rdh, any quality) and test sentences are excluded from training.
"""
import argparse, csv, json, os, random, tarfile, wave
import numpy as np, soundfile as sf
import time as _time
import huggingface_hub as _hh


def _retry(fn):
    """Unauthenticated Hub calls from shared Colab IPs often get HTTP 429: back off and retry (up to ~15 min)."""
    def w(*args, **kw):
        for k in range(8):
            try:
                return fn(*args, **kw)
            except Exception as e:
                if k == 7 or not any(x in str(e) for x in ("429", "Too Many", "502", "503", "504", "timed out", "Connection")):
                    raise
                print(f"Hub busy ({type(e).__name__}); retry {k + 1}/7 in {30 * 2 ** min(k, 4)} s", flush=True)
                _time.sleep(30 * 2 ** min(k, 4))
    return w


hf_hub_download = _retry(_hh.hf_hub_download)
list_repo_files = _retry(_hh.list_repo_files)
import torch.jit as _j; _j.script = getattr(_j, "script", None) or (lambda f: f)  # VITS on new torch

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n-clone", type=int, default=600)
ap.add_argument("--small", action="store_true", help="smoke test: dev split only, few files")
ap.add_argument("--no-mlaad", action="store_true", help="Dutch data only (as in the Colab runs of 20/21-12-2026)")
a = ap.parse_args()
# the 19-12-2026 Dutch TEST set must stay unseen: exclude its Piper voices and its sentences
HERE = os.path.dirname(os.path.abspath(__file__))
TEST = json.load(open(os.path.join(HERE, "..", "..", "validation", "plan.json")))
TEST_SPEAKERS = {"mls", "pim", "nathalie", "rdh"}  # Piper speakers used in the test set (any quality)
TEST_TEXTS = set(TEST["texts"])
os.makedirs(a.out, exist_ok=True); random.seed(0); rows = []
def add(p, label, group, split): rows.append({"path": os.path.abspath(p), "label": label, "group": group, "split": split})

# --- real: FLEURS nl train + dev ---
texts, refs = [], []
for sp in (["dev"] if a.small else ["train", "dev"]):
    tsv = hf_hub_download("google/fleurs", f"data/nl_nl/{sp}.tsv", repo_type="dataset")
    tar = hf_hub_download("google/fleurs", f"data/nl_nl/audio/{sp}.tar.gz", repo_type="dataset")
    d = os.path.join(a.out, "fleurs", sp); os.makedirs(d, exist_ok=True)
    with tarfile.open(tar) as tf: tf.extractall(d, filter="data")
    for r in csv.reader(open(tsv), delimiter="\t"):
        p = next((os.path.join(root, r[1]) for root, _, fs in os.walk(d) if r[1] in fs), None)
        if p:
            add(p, 0, "fleurs_nl", "val" if random.random() < 0.1 else "train"); refs.append(p)
            if r[2] not in TEST_TEXTS: texts.append(r[2])
    if a.small: refs = refs[:20]
if not a.no_mlaad:
    # --- real + fake: MLAAD-tiny (en/de), optional breadth ---
    # one snapshot download (few API calls) with retries; anonymous per-file downloads hit HF rate limits
    import time
    snapshot_download = _retry(_hh.snapshot_download)
    mroot = None
    mall = [f for f in list_repo_files("mueller91/MLAAD-tiny", repo_type="dataset") if f.endswith(".wav")]  # 1 API call
    by_sys = {}
    for f in mall:
        by_sys.setdefault("/".join(f.split("/")[:3]) if f.startswith("fake") else "original", []).append(f)
    rs = random.Random(3)
    msel = [g for k, v in sorted(by_sys.items()) for g in rs.sample(v, min(len(v), 600 if k == "original" else 20))]
    if a.small:
        msel = msel[:12]
    print(f"MLAAD-tiny: {len(msel)} of {len(mall)} files sampled ({len(by_sys) - 1} systems)", flush=True)
    for attempt in range(4):
        try:
            mroot = snapshot_download("mueller91/MLAAD-tiny", repo_type="dataset", allow_patterns=msel, max_workers=4)
            break
        except Exception as e:  # 429 rate limit or network: back off, then continue without MLAAD
            print(f"MLAAD-tiny download attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:120]}", flush=True)
            time.sleep(60 * (attempt + 1))
    if mroot:
        msel = [f for f in msel if os.path.exists(os.path.join(mroot, f)) and os.path.getsize(os.path.join(mroot, f)) > 16044]
        n_real = sum(f.startswith("original") for f in msel)
        print(f"MLAAD-tiny: {len(msel)} files present ({n_real} real)", flush=True)
        if n_real < 100:  # fakes without matching non-Dutch reals would teach 'not Dutch = fake'
            print("WARNING: too few M-AILABS reals downloaded; MLAAD skipped to avoid a language shortcut", flush=True)
            msel = []
        for f in msel:
            add(os.path.join(mroot, f), 0 if f.startswith("original") else 1,
                "mlaad_" + f.split("/")[2] if f.startswith("fake") else "mailabs", "train")
    else:
        print("WARNING: MLAAD-tiny skipped (download failed); training continues with Dutch data only", flush=True)
else:
    print("MLAAD-tiny not used (--no-mlaad)", flush=True)
# --- fake: Piper (2 voices held out for validation) ---
from piper import PiperVoice
# fixed list (no API listing call = one less rate-limited request); test speakers are excluded below anyway
PIPER_NL = ["nl/nl_BE/flemishguy/medium/nl_BE-flemishguy-medium", "nl/nl_NL/alex/medium/nl_NL-alex-medium",
            "nl/nl_NL/ronnie/medium/nl_NL-ronnie-medium"]
voices = [v for v in PIPER_NL if os.path.basename(v).split("-")[1] not in TEST_SPEAKERS]
print("Piper training voices (test voices excluded):", [os.path.basename(v) for v in voices])
val_voices = set(random.sample(voices, 1)); d = os.path.join(a.out, "piper"); os.makedirs(d, exist_ok=True)
for v in voices:
    hf_hub_download("rhasspy/piper-voices", v + ".onnx.json")  # config first: load() reads it next to the .onnx
    pv = PiperVoice.load(hf_hub_download("rhasspy/piper-voices", v + ".onnx"))
    for i, t in enumerate(random.sample(texts, 4 if a.small else 120)):
        out = os.path.join(d, f"{os.path.basename(v)}_{i}.wav")
        with wave.open(out, "wb") as w: pv.synthesize_wav(t, w)
        add(out, 1, "piper_" + os.path.basename(v), "val" if v in val_voices else "train")
# --- fake: MMS-TTS nld ---
import torch
from transformers import AutoTokenizer, VitsModel
tok = AutoTokenizer.from_pretrained("facebook/mms-tts-nld"); m = VitsModel.from_pretrained("facebook/mms-tts-nld").eval()
d = os.path.join(a.out, "mms"); os.makedirs(d, exist_ok=True)
for i, t in enumerate(random.sample(texts, 4 if a.small else 400)):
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
