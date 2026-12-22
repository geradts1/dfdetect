"""Score a list of audio files under all conditions of validation/conditions.py with DF Arena.

  python validation/robust_eval.py --list items.csv --out scores_base.csv [--weights ft.bin] [--conds orig,gsm,...]

items.csv: path,label(0 real/1 fake),system[,set]. Output: one row per file, one column per condition
(mean window logit, higher = more fake) plus the acoustic condition flags of every degraded version
(prefix tel_ / snr_) so that condition-aware calibration can be tested. Resumes from an existing --out.
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
from conditions import CONDITIONS, apply  # noqa: E402

from dfdetect.analyze import audio_conditions  # noqa: E402
from dfdetect.backends.audio_dfarena import DFArenaDetector  # noqa: E402
from dfdetect.media import load_audio  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--list", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--weights")
ap.add_argument("--device", default="cpu")
ap.add_argument("--conds", default=",".join(CONDITIONS))
a = ap.parse_args()
conds = a.conds.split(",")
items = pd.read_csv(a.list)
done = pd.read_csv(a.out) if os.path.exists(a.out) else pd.DataFrame(columns=["path"])
det = DFArenaDetector(a.device, weights=a.weights)
rows = done.to_dict("records")
t0 = time.time()
for k, it in enumerate(items.itertuples()):
    if it.path in set(done.path):
        continue
    w = load_audio(it.path)
    rec = {c: getattr(it, c) for c in items.columns}
    for c in conds:
        try:
            x = apply(w, os.path.basename(it.path), c)
        except Exception as e:  # e.g. a codec missing from this ffmpeg build
            print(f"skip {c}: {type(e).__name__}: {str(e)[:100]}", flush=True)
            rec[c] = np.nan
            continue
        rec[c] = float(np.mean(det.score_audio(x)["logit"]))
        q = audio_conditions(x)
        rec[f"tel_{c}"], rec[f"snr_{c}"] = bool(q.get("telephone_band", False)), q.get("snr_est_db", np.nan)
    rows.append(rec)
    if k % 5 == 0 or k == len(items) - 1:
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"{k + 1}/{len(items)} files, {time.time() - t0:.0f} s", flush=True)
pd.DataFrame(rows).to_csv(a.out, index=False)
print("done", a.out)
