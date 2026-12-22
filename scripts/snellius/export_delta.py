"""Export fine-tuned DF Arena weights as a float16 difference set (changed tensors only) in 9 MB parts,
loadable with --audio-weights <folder>; checks that the export reproduces the fp32 scores."""
import argparse
import hashlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from dfdetect.backends.audio_dfarena import DFArenaDetector  # noqa: E402
from dfdetect.media import load_audio  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--ft", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--check-list"); a = ap.parse_args()
base_p = hf_hub_download("SpeechAntiSpoofingBenchmarks/DF_Arena_500M_V_1", "pytorch_model.bin")
base = torch.load(base_p, map_location="cpu"); base = base.get("state_dict", base)
ft = torch.load(a.ft, map_location="cpu"); ft = ft.get("state_dict", ft)
assert set(base) == set(ft)
delta = {k: (v.half() if v.is_floating_point() else v) for k, v in ft.items() if not torch.equal(v, base[k])}
buf = io.BytesIO(); torch.save(delta, buf); blob = buf.getvalue(); CH = 9 * 1024 * 1024
os.makedirs(a.out, exist_ok=True)
for f in os.listdir(a.out):
    os.remove(os.path.join(a.out, f))
parts = [blob[i:i + CH] for i in range(0, len(blob), CH)]
for i, p in enumerate(parts):
    open(os.path.join(a.out, f"delta.part{i:03d}"), "wb").write(p)
log = os.path.join(os.path.dirname(a.ft), "finetune_log.json")
man = {"base_repo": "SpeechAntiSpoofingBenchmarks/DF_Arena_500M_V_1",
       "base_sha256": hashlib.sha256(open(base_p, "rb").read()).hexdigest(),
       "finetuned_sha256": hashlib.sha256(open(a.ft, "rb").read()).hexdigest(),
       "delta_sha256": hashlib.sha256(blob).hexdigest(), "n_parts": len(parts), "dtype": "float16",
       "n_tensors": len(delta), "n_values": int(sum(v.numel() for v in delta.values())),
       "finetune_log": json.load(open(log)) if os.path.exists(log) else None}
json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
print(len(parts), "parts,", len(delta), "tensors changed")
if a.check_list:
    files = list(pd.read_csv(a.check_list).path)[::9]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d32, d16 = DFArenaDetector(dev, weights=a.ft), DFArenaDetector(dev, weights=a.out)
    s32 = np.array([np.mean(d32.score_audio(load_audio(f))["logit"]) for f in files])
    s16 = np.array([np.mean(d16.score_audio(load_audio(f))["logit"]) for f in files])
    man["check"] = {"n_clips": len(files), "max_abs_logit_diff": float(np.abs(s32 - s16).max())}
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1)
    print("float16 check: max |logit diff| =", man["check"]["max_abs_logit_diff"])
