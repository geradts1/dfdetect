"""Before/after evaluation of DF Arena on the untouched Dutch test set under five conditions:
orig, GSM, Opus 16k, noise(15 dB)+reverb(RT60 0.3 s), noise+reverb+GSM.
  python validation/nl_eval.py --data ../nltest --weights runs/x/pytorch_model.bin --out after.csv"""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dfdetect.augment import add_noise, add_reverb, codec
from dfdetect.backends.audio_dfarena import DFArenaDetector
from dfdetect.media import load_audio
from dfdetect.metrics import report
ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True, help="folder with plan.json, real_raw/, fake/")
ap.add_argument("--weights"); ap.add_argument("--out", required=True); ap.add_argument("--device"); ap.add_argument("--limit", type=int)
a = ap.parse_args()
plan = json.load(open(os.path.join(a.data, "plan.json")))
raw = glob.glob(os.path.join(a.data, "real_raw", "*"))[0]
items = [(os.path.join(raw, f), 0) for f in plan["real"]] + [(f, 1) for f in sorted(glob.glob(os.path.join(a.data, "fake", "*.wav")))]
if a.limit: items = items[: a.limit // 2] + items[-a.limit // 2:]
det = DFArenaDetector(a.device, weights=a.weights)
def conds(w, rng):
    nr = add_noise(add_reverb(w, rng, rt60=0.3), rng, snr_db=15)
    return {"orig": w, "gsm": codec(w, "gsm"), "opus": codec(w, "opus"), "noise_reverb": nr, "noise_reverb_gsm": codec(nr, "gsm")}
rows = []
for p, y in items:
    rng = np.random.default_rng(abs(hash(os.path.basename(p))) % 2**32)
    rec = {"path": os.path.basename(p), "label": y, "system": "bonafide" if y == 0 else os.path.basename(p).rsplit("_", 1)[0]}
    for k, w in conds(load_audio(p), rng).items():
        rec[k] = float(np.mean(det.score_audio(w)["logit"]))
    rows.append(rec)
d = pd.DataFrame(rows); d.to_csv(a.out, index=False)
for k in ["orig", "gsm", "opus", "noise_reverb", "noise_reverb_gsm"]:
    r = report(d.label, d[k]); print(f"{k:17s} AUC {r['AUC']:.3f} EER {r['EER']:.3f} | echt > 0: {(d[d.label==0][k] > 0).mean():.2f}")
