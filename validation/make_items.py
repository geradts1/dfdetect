"""Item lists for robust_eval.py.
  python validation/make_items.py nl --data <nltest folder> --out nl_items.csv
  python validation/make_items.py mlaad --out mlaad_items.csv [--n-real 60 --per-system 2]   (downloads a sample)"""
import argparse
import glob
import json
import os
import random
import time

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["nl", "mlaad"])
ap.add_argument("--data")
ap.add_argument("--out", required=True)
ap.add_argument("--n-real", type=int, default=60)
ap.add_argument("--per-system", type=int, default=2)
a = ap.parse_args()
if a.kind == "nl":
    plan = json.load(open(os.path.join(a.data, "plan.json")))
    raw = glob.glob(os.path.join(a.data, "real_raw", "*"))[0]
    rows = [(os.path.join(raw, f), 0, "bonafide") for f in plan["real"]]
    rows += [(f, 1, os.path.basename(f).rsplit("_", 1)[0]) for f in sorted(glob.glob(os.path.join(a.data, "fake", "*.wav")))]
    d = pd.DataFrame(rows, columns=["path", "label", "system"]); d["set"] = "nl_test"
else:
    from huggingface_hub import list_repo_files, snapshot_download
    fs = [f for f in list_repo_files("mueller91/MLAAD-tiny", repo_type="dataset") if f.endswith(".wav")]
    rs = random.Random(7)
    real = [f for f in fs if f.startswith(("original/en", "original/de"))]
    by = {}
    for f in fs:
        if f.startswith(("fake/en", "fake/de")):
            by.setdefault("/".join(f.split("/")[:3]), []).append(f)
    sel = rs.sample(real, min(a.n_real, len(real))) + [g for k in sorted(by) for g in rs.sample(by[k], min(a.per_system, len(by[k])))]
    root = None
    for k in range(6):
        try:
            root = snapshot_download("mueller91/MLAAD-tiny", repo_type="dataset", allow_patterns=sel, max_workers=4)
            break
        except Exception as e:
            print(f"MLAAD busy ({type(e).__name__}), retry in {60 * (k + 1)} s", flush=True)
            time.sleep(60 * (k + 1))
    rows = [(os.path.join(root, f), int(f.startswith("fake")),
             f.split("/")[2] if f.startswith("fake") else "bonafide_" + f.split("/")[1])
            for f in sel if root and os.path.exists(os.path.join(root, f)) and os.path.getsize(os.path.join(root, f)) > 16044]
    d = pd.DataFrame(rows, columns=["path", "label", "system"]); d["set"] = "mlaad"
    d["lang"] = [p.split("/fake/")[-1][:2] if "/fake/" in p else p.split("/original/")[-1][:2] for p in d.path]
d.to_csv(a.out, index=False)
print(a.out, len(d), d.label.value_counts().to_dict())
