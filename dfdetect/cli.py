"""dfdetect CLI.

  dfdetect analyze FILE [--calibration cal.json] [--out report.json]
  dfdetect score   MANIFEST.csv --out scores.csv      (columns: path,label[,group])
  dfdetect calibrate scores.csv --out cal.json        (fits per-modality fusers)
  dfdetect evaluate  scores.csv [--calibration cal.json]  (AUC/EER/TPR@FPR/Cllr)
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd


def _label(v) -> int:
    s = str(v).strip().lower()
    return 0 if s in ("0", "real", "bonafide", "bona-fide", "authentic", "pristine") else 1


def _chan(a):
    mains = None if str(a.mains).lower() == "auto" else float(a.mains)
    return {"temporal": not a.no_temporal, "rppg": not a.no_rppg, "enf": not a.no_enf, "rhythm": a.rhythm,
            "mains_hz": mains, "enf_reference": getattr(a, "enf_reference", None)}


def cmd_enf(a):
    """Stand-alone ENF analysis (+ optional timestamp matching against a grid reference)."""
    from .analyze import load_enf_reference
    from .backends.enf import ENFAnalyzer
    from .media import load_audio

    mains = None if str(a.mains).lower() == "auto" else float(a.mains)
    wav = load_audio(a.file, sr=a.sr)
    res = ENFAnalyzer(nominal=mains).analyze(wav, a.sr)
    if a.reference and res.get("status") == "ok":
        ref = load_enf_reference(a.reference)
        res["reference_match"] = ENFAnalyzer.match_reference(res["trace_hz"], ref["hz"], ref_step_s=ref["step_s"])
        if a.reference_start:
            import datetime as dt
            t0 = dt.datetime.fromisoformat(a.reference_start)
            # trace frame 0 is centred 4 s after the recording start (8 s window)
            res["reference_match"]["estimated_recording_start"] = (t0 + dt.timedelta(seconds=res["reference_match"]["offset_s"])).isoformat()
        rho = res["reference_match"]["rho"]
        res["reference_match"]["reliability"] = ("hoog (rho >= 0,6: op ENF-WHU 9/9 binnen 3 s)" if rho >= 0.6 else
                                                 "laag (rho < 0,35: op ENF-WHU onbetrouwbaar)" if rho < 0.35 else "onzeker")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2, default=float)
    res.pop("trace_hz", None)
    print(json.dumps(res, indent=2, default=float))


def cmd_analyze(a):
    from .analyze import Analyzer

    an = Analyzer(a.device, a.calibration, video_frames=a.frames, face_model=a.face_model, audio_weights=a.audio_weights, **_chan(a))
    for p in a.files:
        rep = an.analyze(p, a.case_id)
        js = json.dumps(rep, indent=2, ensure_ascii=False, default=float)
        if a.out and len(a.files) == 1:
            open(a.out, "w").write(js)
        print(js if not a.quiet else json.dumps({"file": p, "features": rep["features"], "evaluation": rep["evaluation"]}, indent=2, default=float))


def cmd_score(a):
    from .analyze import Analyzer

    df = pd.read_csv(a.manifest)
    an = Analyzer(a.device, None, video_frames=a.frames, face_model=a.face_model, audio_weights=a.audio_weights, **_chan(a))
    rows = []
    for i, r in df.iterrows():
        try:
            rep = an.analyze(r["path"])
            rows.append({"path": r["path"], "label": _label(r["label"]), "group": r.get("group", ""),
                         "media_type": rep["media_type"], "sha256": rep["sha256"],
                         "condition": (rep.get("condition") or {}).get("audio" if rep["media_type"] == "audio" else "video.audio", ""),
                         **rep["features"]})
        except Exception as e:  # keep going, log failures explicitly
            rows.append({"path": r["path"], "label": _label(r["label"]), "error": repr(e)})
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(df)}", file=sys.stderr)
            pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)


def family(c: str) -> str:
    """'video.gend.mean' -> 'video.gend'; 'video.audio.enf.snr_db' -> 'video.audio.enf'."""
    parts = c.split(".")
    return ".".join(parts[:3]) if len(parts) > 2 and parts[1] == "audio" and parts[0] == "video" else ".".join(parts[:2])


def _feature_sets(df, mt, core_frac=0.5):
    """Feature subsets to fit fusers for. 'Core' channels are present in >= core_frac of the
    reference items (e.g. B-Free, CaDet); optional channels (face, rPPG, audio, ENF) are often
    missing, so we also fit core+channel and core-minus-channel fusers. At analysis time the
    largest fuser whose features are all available is used."""
    cols = [c for c in df.columns if c.startswith(mt + ".") and df[c].notna().any()]
    fams = sorted({family(c) for c in cols})
    feats = {}
    for f in fams:  # per family: robust aggregates (mean/top25); max only if nothing else exists
        fc = [c for c in cols if family(c) == f]
        feats[f] = [c for c in fc if not c.endswith(".max")] or fc
    cov = {f: df[feats[f]].notna().all(axis=1).mean() for f in fams}
    core = [f for f in fams if cov[f] >= core_frac]
    opt = [f for f in fams if f not in core]
    flat = lambda fs: [c for f in fs for c in feats[f]]  # noqa: E731
    sets = [flat(core)]
    sets += [flat([f]) for f in fams]
    sets += [flat(core + [f]) for f in opt]
    if len(core) > 2:
        sets += [flat([g for g in core if g != f]) for f in core]
    sets.append(flat(fams))
    out, seen = [], set()
    for s_ in sets:
        if s_ and tuple(s_) not in seen:
            seen.add(tuple(s_))
            out.append(s_)
    return out


def cmd_calibrate(a):
    from .calibration import CalibrationSet, Fuser

    df = pd.read_csv(a.scores)
    cs = CalibrationSet()
    for mt in sorted(df["media_type"].dropna().unique()):
        sub = df[df["media_type"] == mt]
        for feats in _feature_sets(sub, mt):
            d = sub.dropna(subset=feats)
            if d["label"].nunique() < 2 or len(d) < a.min_n:
                continue
            f = Fuser(feats).fit(d[feats].values, d["label"].values, meta={"source": a.scores, "media_type": mt})
            cs.fusers[CalibrationSet.key(feats)] = f
            print(f"[{mt}] {feats} -> n={len(d)}")
            if getattr(a, "by_condition", False) and "condition" in d:
                for cond, dc in d.groupby(d["condition"].fillna("unknown")):
                    if dc["label"].nunique() < 2 or dc["label"].value_counts().min() < a.min_n // 2:
                        print(f"  [{mt}@{cond}] too few items per class ({dc['label'].value_counts().to_dict()}), skipped")
                        continue
                    fc = Fuser(feats).fit(dc[feats].values, dc["label"].values,
                                          meta={"source": a.scores, "media_type": mt, "condition": cond})
                    cs.fusers[CalibrationSet.key(feats) + "@" + cond] = fc
                    print(f"  [{mt}@{cond}] n={len(dc)}")
    cs.save(a.out)
    print("saved", a.out)


def cmd_evaluate(a):
    from .calibration import CalibrationSet
    from .metrics import report

    df = pd.read_csv(a.scores)
    cs = CalibrationSet.load(a.calibration) if a.calibration else None
    out = {}
    for mt in sorted(df["media_type"].dropna().unique()):
        sub = df[df["media_type"] == mt]
        for c in [c for c in sub.columns if c.startswith(mt + ".")]:
            d = sub.dropna(subset=[c])
            if d["label"].nunique() == 2:
                out[c] = report(d["label"], d[c])
        if cs:
            for k, f in cs.fusers.items():
                if not f.features[0].startswith(mt):
                    continue
                d = sub.dropna(subset=f.features)
                if "condition" in f.meta and "condition" in d:
                    d = d[d["condition"] == f.meta["condition"]]
                if d["label"].nunique() == 2:
                    ln = f.ln_lr(d[f.features].values)
                    out[f"FUSED[{k}]"] = report(d["label"], ln, ln)
            # as used in casework: per item the fuser the Analyzer would pick (condition-specific if available)
            ys, lns = [], []
            for _, r in sub.iterrows():
                feats = {c: r[c] for c in sub.columns if c.startswith(mt + ".") and pd.notna(r[c])}
                f = cs.get(feats, condition=r.get("condition") if "condition" in sub else None)
                if f is not None:
                    ys.append(r["label"]); lns.append(float(f.ln_lr(np.array([[feats[c] for c in f.features]]))[0]))
            if len(set(ys)) == 2:
                out[f"ROUTED[{mt}]"] = report(np.array(ys), np.array(lns), np.array(lns))
    print(pd.DataFrame(out).T.round(4).to_string())
    if a.out:
        pd.DataFrame(out).T.to_csv(a.out)


def main(argv=None):
    p = argparse.ArgumentParser("dfdetect")
    p.add_argument("--device", default=None)
    p.add_argument("--face-model", default="yermandy/GenD_CLIP_L_14", help="HF id or local fine-tuned folder")
    p.add_argument("--audio-weights", default=None, help="fine-tuned DF Arena: state_dict file, or a delta folder (manifest.json + delta.part*)")
    p.add_argument("--no-temporal", action="store_true", help="skip CaDet / ReStraV on video")
    p.add_argument("--no-rppg", action="store_true", help="skip heart-rate (rPPG) analysis on video")
    p.add_argument("--no-enf", action="store_true", help="skip ENF analysis on audio")
    p.add_argument("--rhythm", action="store_true", help="also run the VAE Rhythm phase scan (GPU advised)")
    p.add_argument("--mains", default="50", help="ENF nominal frequency: 50, 60 or auto")
    p.add_argument("--enf-reference", default=None, help="grid ENF reference (csv with Hz per second, or mains .wav)")
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("analyze"); s.add_argument("files", nargs="+"); s.add_argument("--calibration"); s.add_argument("--out")
    s.add_argument("--case-id"); s.add_argument("--frames", type=int, default=32); s.add_argument("-q", "--quiet", action="store_true")
    s.set_defaults(fn=cmd_analyze)
    s = sp.add_parser("score"); s.add_argument("manifest"); s.add_argument("--out", required=True); s.add_argument("--frames", type=int, default=16)
    s.set_defaults(fn=cmd_score)
    s = sp.add_parser("enf"); s.add_argument("file"); s.add_argument("--reference"); s.add_argument("--out")
    s.add_argument("--reference-start", help="ISO time of the first reference sample, e.g. 2026-03-01T00:00:00+01:00")
    s.add_argument("--sr", type=int, default=16000); s.set_defaults(fn=cmd_enf)
    s = sp.add_parser("calibrate"); s.add_argument("scores"); s.add_argument("--out", required=True); s.add_argument("--min-n", type=int, default=20)
    s.add_argument("--by-condition", action="store_true", help="also fit per acoustic condition (clean/telephone/noisy)"); s.set_defaults(fn=cmd_calibrate)
    s = sp.add_parser("evaluate"); s.add_argument("scores"); s.add_argument("--calibration"); s.add_argument("--out"); s.set_defaults(fn=cmd_evaluate)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
