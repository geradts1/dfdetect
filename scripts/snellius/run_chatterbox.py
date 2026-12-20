"""Chatterbox Multilingual voice clones of FLEURS speakers (GPU). Appends to train.csv / val.csv."""
import argparse, csv, json, os, random, sys, torchaudio as ta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from _perth_fix import ensure_perth; ensure_perth()
from chatterbox.mtl_tts import ChatterboxMultilingualTTS
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=600); a = ap.parse_args()
plan = json.load(open(os.path.join(a.out, "clone_plan.json"))); random.seed(1)
m = ChatterboxMultilingualTTS.from_pretrained(device="cuda"); d = os.path.join(a.out, "chatterbox"); os.makedirs(d, exist_ok=True)
rows = {"train": [], "val": []}
for i in range(a.n):
    ref, txt = random.choice(plan["refs"]), random.choice(plan["texts"])
    out = os.path.join(d, f"clone_{i}.wav"); ta.save(out, m.generate(txt, language_id="nl", audio_prompt_path=ref), m.sr)
    rows["val" if i % 10 == 0 else "train"].append({"path": out, "label": 1, "group": "chatterbox_clone"})
for sp, rr in rows.items():
    with open(os.path.join(a.out, f"{sp}.csv"), "a", newline="") as fh:
        csv.DictWriter(fh, ["path", "label", "group"]).writerows(rr)
print({k: len(v) for k, v in rows.items()})
