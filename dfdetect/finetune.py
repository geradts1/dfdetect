"""Parameter-efficient adaptation to NEW data (newest generators / casework-like material).

Strategy (GenD, WACV 2026): freeze the foundation encoder, train only the
LayerNorm affine parameters + the classification head (~0.03% of weights).
This is cheap enough to re-run every time a new generator appears, and the
low capacity limits overfitting to the new set.

  python -m dfdetect.finetune face  train.csv --val val.csv --out runs/gend_2026q4
  python -m dfdetect.finetune audio train.csv --val val.csv --out runs/dfarena_2026q4

CSV columns: path,label  (label 0/real/bonafide or 1/fake/spoof). For "face",
paths may be full images/frames; faces are detected+aligned once and cached.

Afterwards ALWAYS: re-score a held-out set with `dfdetect score`, re-fit the
calibration (`dfdetect calibrate`) and report Cllr/minCllr per generator.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .cli import _label


def _trainable(model: nn.Module, head_keywords=("head", "linear", "classifier", "fc_out", "out_layer")):
    n_train = 0
    for n, p in model.named_parameters():
        is_norm = any(k in n.lower() for k in ("layernorm", "layer_norm", "ln_", ".ln", "norm1", "norm2", "norm.", "pre_layrnorm", "post_layernorm"))
        is_head = any(k in n.lower() for k in head_keywords)
        p.requires_grad = bool(is_norm or is_head)
        n_train += p.numel() if p.requires_grad else 0
    n_all = sum(p.numel() for p in model.parameters())
    return n_train, n_all


def _face_items(csv, cache_dir):
    from PIL import Image

    from .backends.face_gend import FaceFinder
    from .media import load_image, media_type, video_frames

    os.makedirs(cache_dir, exist_ok=True)
    ff, items = None, []
    for path, lab in pd.read_csv(csv)[["path", "label"]].values:
        key = os.path.join(cache_dir, f"{abs(hash(path))}.png")
        if not os.path.exists(key):
            ff = ff or FaceFinder()
            frames = video_frames(path, 8)[0] if media_type(path) == "video" else [load_image(path)]
            crops = [f[0][2] for f in (ff.faces(fr, max_faces=1) for fr in frames) if f]
            for j, c in enumerate(crops):
                Image.fromarray(c).save(key.replace(".png", f"_{j}.png"))
            open(key, "wb").close()
        base = key[:-4]
        j = 0
        while os.path.exists(f"{base}_{j}.png"):
            items.append((f"{base}_{j}.png", _label(lab)))
            j += 1
    return items


def finetune_face(a):
    from PIL import Image

    from .backends.face_gend import GenDDetector

    det = GenDDetector(a.device or "cpu", a.base or "yermandy/GenD_CLIP_L_14")
    det.ensure_loaded()
    model = det.model
    model.train()
    n_tr, n_all = _trainable(model)
    print(f"trainable {n_tr:,} / {n_all:,} ({100 * n_tr / n_all:.3f}%)")
    tr = _face_items(a.train, os.path.join(a.out, "cache"))
    va = _face_items(a.val, os.path.join(a.out, "cache")) if a.val else []
    pre = model.feature_extractor.preprocess
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    ce = nn.CrossEntropyLoss()

    def batches(items, shuffle):
        items = items[:]
        if shuffle:
            random.shuffle(items)
        for i in range(0, len(items), a.bs):
            b = items[i:i + a.bs]
            yield torch.stack([pre(Image.open(p).convert("RGB")) for p, _ in b]), torch.tensor([y for _, y in b])

    hist = []
    for ep in range(a.epochs):
        model.train()
        tot = 0.0
        for x, y in batches(tr, True):
            loss = ce(model(x.to(det.device)), y.to(det.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        rec = {"epoch": ep, "train_loss": tot / max(len(tr), 1)}
        if va:
            model.eval()
            with torch.no_grad():
                s, ys = [], []
                for x, y in batches(va, False):
                    lo = model(x.to(det.device)).float().cpu()
                    s += (lo[:, 1] - lo[:, 0]).tolist()
                    ys += y.tolist()
            from .metrics import report
            if len(set(ys)) == 2:
                rec.update({k: report(ys, s)[k] for k in ("AUC", "EER", "minCllr")})
        hist.append(rec)
        print(rec)
    model.save_pretrained(a.out)
    json.dump({"base": det.repo_id, "train": a.train, "history": hist}, open(os.path.join(a.out, "finetune_log.json"), "w"), indent=2)
    print("saved", a.out, "-> use with Analyzer(face_model=<that folder>)")


def finetune_audio(a):
    """DF Arena: train conformer back-end + all LayerNorms, with label-independent acoustic
    augmentation (noise, reverb, GSM/AMR/Opus/MP3/AAC/mu-law, gain) on BOTH classes.
    Validates every epoch on --val (also under a fixed 'noise+reverb+GSM' condition) and keeps
    the checkpoint with the lowest mean EER over clean and degraded validation."""
    from .augment import add_noise, add_reverb, codec, random_chain
    from .backends.audio_dfarena import WIN, DFArenaDetector
    from .media import load_audio
    from .metrics import report

    det = DFArenaDetector(a.device or "cpu")
    det.ensure_loaded()
    net = det.net
    n_tr, n_all = _trainable(net, head_keywords=("conformer", "fc", "classifier", "attn_pool", "gate"))
    print(f"trainable {n_tr:,} / {n_all:,} ({100 * n_tr / n_all:.3f}%)", flush=True)
    rng = np.random.default_rng(a.seed)
    random.seed(a.seed)
    def load(csv_path):  # skip empty / very short clips (e.g. a failed TTS generation)
        out, bad = [], 0
        for p, l in pd.read_csv(csv_path)[["path", "label"]].values:
            try:
                w = load_audio(p)
            except Exception:
                w = np.zeros(0, np.float32)
            if len(w) < 8000 or not np.isfinite(w).all() or np.abs(w).max() == 0:
                bad += 1
                continue
            out.append((w, _label(l)))
        if bad:
            print(f"{csv_path}: skipped {bad} empty/short/silent clips", flush=True)
        return out

    train = load(a.train)
    print(f"train: {len(train)} clips ({sum(y for _, y in train)} fake)", flush=True)
    val = load(a.val) if a.val else []
    vrng = np.random.default_rng(1234)
    val_deg = [(codec(add_noise(add_reverb(w, vrng, rt60=0.3), vrng, snr_db=15), "gsm"), y) for w, y in val]
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()  # model outputs [spoof, bonafide]; our label 1 = fake -> class 0

    def crop(w):
        if len(w) > WIN:
            s = random.randint(0, len(w) - WIN)
            return w[s:s + WIN]
        return np.tile(w, WIN // max(len(w), 1) + 1)[:WIN]

    def evaluate(data):
        net.eval()
        ys, ss = [], []
        with torch.no_grad():
            for w, y in data:
                ss.append(float(np.mean(det.score_audio(w)["logit"])))
                ys.append(y)
        net.train()
        return report(ys, ss) if len(set(ys)) == 2 else {}

    import time
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(max(4, (os.cpu_count() or 4)))
    best, hist = 9.0, []
    if val:
        r0, r1 = evaluate(val), evaluate(val_deg)
        print({"epoch": "before", "EER_clean": r0["EER"], "EER_degraded": r1["EER"], "AUC_degraded": r1["AUC"]}, flush=True)
    for ep in range(a.epochs):
        net.train()
        random.shuffle(train)
        tot = 0.0
        t0 = time.time()
        nb = (len(train) + a.bs - 1) // a.bs

        def prep(item, seed):
            w, y = item
            r = np.random.default_rng(seed)
            w = crop(w)
            if r.random() < a.p_aug:
                w = crop(random_chain(w, r)[0])
            return w.astype(np.float32), (0 if y == 1 else 1)

        def batch(i):  # augmentation runs ffmpeg subprocesses -> threads overlap them with the GPU step
            seeds = rng.integers(0, 2**31, size=len(train[i:i + a.bs]))
            return list(pool.map(prep, train[i:i + a.bs], seeds))

        nxt = pool.submit(batch, 0)
        for bi, i in enumerate(range(0, len(train), a.bs)):
            items = nxt.result()
            if i + a.bs < len(train):
                nxt = pool.submit(batch, i + a.bs)
            xs, ys = [x for x, _ in items], [y for _, y in items]
            if bi % 50 == 0:
                print(f"  epoch {ep} batch {bi}/{nb} ({time.time() - t0:.0f} s)", flush=True)
            out = net(torch.from_numpy(np.stack(xs)).to(det.device)).reshape(-1, 2)
            loss = ce(out, torch.tensor(ys, device=det.device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(ys)
        rec = {"epoch": ep, "train_loss": tot / len(train)}
        if val:
            r0, r1 = evaluate(val), evaluate(val_deg)
            rec.update({"EER_clean": r0["EER"], "EER_degraded": r1["EER"], "AUC_degraded": r1["AUC"]})
            score = (r0["EER"] + r1["EER"]) / 2
            if score < best:
                best = score
                torch.save(net.state_dict(), os.path.join(a.out, "pytorch_model.bin"))
                rec["saved"] = True
        else:
            torch.save(net.state_dict(), os.path.join(a.out, "pytorch_model.bin"))
        hist.append(rec)
        print(rec, flush=True)
    json.dump({"base": det.repo_id, "train": a.train, "val": a.val, "p_aug": a.p_aug, "history": hist},
              open(os.path.join(a.out, "finetune_log.json"), "w"), indent=2, default=float)
    print("saved", a.out, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser("dfdetect.finetune")
    p.add_argument("modality", choices=["face", "audio"])
    p.add_argument("train")
    p.add_argument("--val")
    p.add_argument("--out", required=True)
    p.add_argument("--base")
    p.add_argument("--device")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default 1e-4 face, 1e-5 audio")
    p.add_argument("--p-aug", type=float, default=0.8, help="audio: probability of a random degradation chain")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    a.lr = a.lr or (1e-4 if a.modality == "face" else 1e-5)
    os.makedirs(a.out, exist_ok=True)
    (finetune_face if a.modality == "face" else finetune_audio)(a)


if __name__ == "__main__":
    main()
