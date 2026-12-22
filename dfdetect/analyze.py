"""End-to-end analysis of one file -> structured, reproducible report."""
from __future__ import annotations

import datetime as dt
import os
import platform

import numpy as np

from . import __version__
from .backends.base import file_sha256
from .calibration import CalibrationSet, verbal_scale
from .media import image_metadata, load_audio, load_image, media_type, video_frames


def load_enf_reference(path: str) -> dict:
    """Reference ENF: CSV with a frequency column (Hz; 1 value per step) and optional 'step_s'
    header comment, or a mains recording WAV (analysed with the fundamental only)."""
    import pandas as pd

    if path.lower().endswith(".wav"):
        import soundfile as sf

        from .backends.enf import ENFAnalyzer
        x, sr = sf.read(path)
        x = x if x.ndim == 1 else x.mean(1)
        a = ENFAnalyzer(nominal=None, harmonics=(1,), fs_work=400 if sr % 400 == 0 else 1000).analyze(x, sr)
        return {"hz": a["trace_hz"], "step_s": 1.0}
    df = pd.read_csv(path)
    col = [c for c in df.columns if c.lower() in ("hz", "freq", "frequency", "f")] or [df.columns[-1]]
    step = float(df["step_s"].iloc[0]) if "step_s" in df.columns else 1.0
    return {"hz": df[col[0]].astype(float).tolist(), "step_s": step}


def _agg(v, prefix):
    v = np.asarray([x for x in v if x is not None], dtype=float)
    if len(v) == 0:
        return {}
    k = max(1, int(np.ceil(len(v) / 4)))
    return {f"{prefix}.mean": float(v.mean()), f"{prefix}.top25": float(np.sort(v)[-k:].mean()), f"{prefix}.max": float(v.max())}


def audio_conditions(wav, sr=16000) -> dict:
    """Cheap acoustic condition check. Validation (18-12-2026, Dutch FLEURS vs TTS) showed that
    noise + reverberation + GSM make DF Arena unreliable (AUC 0.60, real speech scored as 'fake').
    Flags: telephone bandwidth (energy in 4.2-7.5 kHz < 10^-4.5) and low estimated SNR (< 28 dB)."""
    x = np.asarray(wav, dtype=np.float64)
    if len(x) < sr:
        return {}
    n = 512
    frames = x[: len(x) // n * n].reshape(-1, n)
    spec = (np.abs(np.fft.rfft(frames * np.hanning(n), axis=1)) ** 2).sum(0)
    f = np.fft.rfftfreq(n, 1 / sr)
    c = np.cumsum(spec) / (spec.sum() + 1e-20)
    rolloff = float(f[np.searchsorted(c, 0.99)])
    hf = float(spec[(f >= 4200) & (f <= 7500)].sum() / (spec.sum() + 1e-20))
    e = (frames ** 2).mean(1) + 1e-12
    snr = float(10 * np.log10(np.percentile(e, 95) / np.percentile(e, 10)))
    # thresholds chosen on the 18-12-2026 Dutch validation: clean originals SNR >= 31 dB,
    # noise+reverb <= 23 dB; GSM leaves < 10^-4.9 of the energy in 4.2-7.5 kHz (originals > 10^-3.8)
    return {"rolloff99_hz": rolloff, "hf_energy_ratio": hf, "snr_est_db": snr,
            "telephone_band": hf < 10 ** -4.5, "noisy": snr < 28}


def condition_group(cond: dict) -> str:
    """Coarse acoustic condition used to pick a condition-specific calibration:
    'clean', 'telephone' (narrow band), 'noisy' (SNR < 28 dB) or 'telephone+noisy'."""
    if not cond:
        return "unknown"
    t, n = bool(cond.get("telephone_band")), bool(cond.get("noisy"))
    return "telephone+noisy" if t and n else "telephone" if t else "noisy" if n else "clean"


def _sig(x):
    return float(1 / (1 + np.exp(-x)))


# features that are detector logits (higher = more fake); only these get an indicative sigmoid
LOGIT_FAMILIES = ("bfree", "commfor", "gend", "dfarena", "cadet")

ENF_KEYS = ("snr_db", "harmonic_corr", "std_mHz", "phase_jump_z")
RPPG_KEYS = ("snr_db", "roi_coherence", "roi_hr_spread_bpm", "hr_stability_bpm", "face_minus_bg_snr_db")
RESTRAV_KEYS = ("theta_mean", "theta_var", "dist_mean", "dist_cv")


def _finite(d, prefix, keys):
    out = {}
    for k in keys:
        v = d.get(k)
        if v is not None and np.isfinite(v):
            out[f"{prefix}.{k}"] = float(v)
    return out


class Analyzer:
    """Lazily loads only the detectors a given file needs."""

    def __init__(self, device=None, calibration: str | None = None, face_model="yermandy/GenD_CLIP_L_14",
                 video_frames: int = 32, use_bfree_on_video: bool = True, audio_weights: str | None = None,
                 temporal: bool = True, rppg: bool = True, enf: bool = True, rhythm: bool = False,
                 mains_hz: float | None = 50.0, enf_reference: str | None = None):
        self.device = device
        self.calib = CalibrationSet.load(calibration) if calibration else None
        self.calib_path = calibration
        self.face_model = face_model
        self.n_frames = video_frames
        self.use_bfree_on_video = use_bfree_on_video
        self.audio_weights = audio_weights
        self.do_temporal, self.do_rppg, self.do_enf, self.do_rhythm = temporal, rppg, enf, rhythm
        self.mains = mains_hz
        self.enf_ref = enf_reference
        self._d = {}

    # lazy detectors -----------------------------------------------------
    def _get(self, key):
        if key not in self._d:
            if key == "bfree":
                from .backends.image_bfree import BFreeDetector
                self._d[key] = BFreeDetector(self.device)
            elif key == "commfor":
                from .backends.image_commfor import CommForDetector
                self._d[key] = CommForDetector(self.device)
            elif key == "gend":
                from .backends.face_gend import GenDDetector
                self._d[key] = GenDDetector(self.device, self.face_model)
            elif key == "faces":
                from .backends.face_gend import FaceFinder
                self._d[key] = FaceFinder()
            elif key == "audio":
                from .backends.audio_dfarena import DFArenaDetector
                self._d[key] = DFArenaDetector(self.device, weights=self.audio_weights)
            elif key == "cadet":
                from .backends.temporal import CaDetDetector
                self._d[key] = CaDetDetector(self.device)
            elif key == "restrav":
                from .backends.temporal import ReStraVFeatures
                self._d[key] = ReStraVFeatures(self.device)
            elif key == "rhythm":
                from .backends.temporal import VAERhythmScanner
                self._d[key] = VAERhythmScanner(self.device)
            elif key == "rppg":
                from .backends.rppg import RPPGAnalyzer
                self._d[key] = RPPGAnalyzer(self._get("faces"), mains=self.mains)
            elif key == "enf":
                from .backends.enf import ENFAnalyzer
                self._d[key] = ENFAnalyzer(nominal=self.mains)
        return self._d[key]

    # per modality -------------------------------------------------------
    def _image(self, path, rep):
        rgb = load_image(path)
        rep["media"] = image_metadata(path)
        b = self._get("bfree").score_image(rgb)
        cf = self._get("commfor").score_image(rgb)
        faces = self._get("faces").faces(rgb)
        g = self._get("gend").score_faces([f[2] for f in faces])
        rep["detail"] = {"bfree_logit": b, "commfor_logit": cf, "faces": [{"bbox": f[0], "det_score": f[1], "gend_logit": s} for f, s in zip(faces, g)]}
        feats = {"image.bfree": b, "image.commfor": cf}
        if g:
            feats["image.gend.max"] = float(max(g))
        else:
            rep["warnings"].append("Geen gezicht gevonden: alleen het algemene AI-beeld-model (B-Free) is gebruikt.")
        if min(rgb.shape[:2]) < 256:
            rep["warnings"].append("Lage resolutie (<256 px): detectorbetrouwbaarheid neemt sterk af.")
        return feats

    def _audio_array(self, wav, rep, prefix):
        if len(wav) < 16000:
            rep["warnings"].append(f"{prefix}: minder dan 1 s audio, niet beoordeeld.")
            return {}
        if len(wav) < 3 * 16000:
            rep["warnings"].append(f"{prefix}: korte opname (<3 s); score is onzeker.")
        cond = audio_conditions(wav)
        rep["detail"][f"{prefix}_conditions"] = cond
        rep.setdefault("condition", {})[prefix] = condition_group(cond)
        if cond.get("telephone_band") or cond.get("noisy"):
            rep["warnings"].append(
                f"{prefix}: opnamecondities buiten het gevalideerde domein "
                f"({'telefoonbandbreedte' if cond.get('telephone_band') else ''}"
                f"{', ' if cond.get('telephone_band') and cond.get('noisy') else ''}"
                f"{'veel ruis/galm (SNR ~%.0f dB)' % cond['snr_est_db'] if cond.get('noisy') else ''}). "
                "Bij ruis+galm+GSM scoorden ook echte opnames 'nep' (validatie: AUC 0,60). "
                "Alleen rapporteren met een kalibratie op opnames onder dezelfde condities.")
        res = self._get("audio").score_audio(wav)
        rep["detail"][f"{prefix}_timeline"] = res
        feats = _agg(res["logit"], f"{prefix}.dfarena")
        if self.do_enf:
            feats.update(self._enf(wav, rep, prefix))
        return feats

    def _enf(self, wav, rep, prefix):
        e = self._get("enf").analyze(wav, 16000)
        if e.get("status") == "ok" and self.enf_ref:
            from .backends.enf import ENFAnalyzer
            ref = load_enf_reference(self.enf_ref)
            e["reference_match"] = ENFAnalyzer.match_reference(e["trace_hz"], ref["hz"], ref_step_s=ref["step_s"])
            e["reference_match"]["reference"] = self.enf_ref
            e["reference_match"]["note"] = ("Gevalideerd op ENF-WHU: alle matches met rho >= 0,6 lagen binnen 3 s van de "
                                            "werkelijke tijd; rho < 0,35 was onbetrouwbaar.")
        rep["detail"][f"{prefix}_enf"] = e
        if e.get("status") != "ok":
            rep["warnings"].append(f"{prefix}: ENF niet beoordeeld ({e.get('status')}).")
            return {}
        return _finite(e, f"{prefix}.enf", ENF_KEYS)

    def _audio(self, path, rep):
        wav = load_audio(path)
        rep["media"] = {"duration_s": len(wav) / 16000}
        rep["detail"] = {}
        return self._audio_array(wav, rep, "audio")

    def _video(self, path, rep):
        frames, ts, info = video_frames(path, self.n_frames)
        rep["media"] = info
        rep["detail"] = {"frames": []}
        ff = self._get("faces")
        b_all, g_all, c_all = [], [], []
        for fr, t in zip(frames, ts):
            row = {"t_s": t}
            if self.use_bfree_on_video:
                row["bfree_logit"] = self._get("bfree").score_image(fr)
                b_all.append(row["bfree_logit"])
            row["commfor_logit"] = self._get("commfor").score_image(fr)
            c_all.append(row["commfor_logit"])
            faces = ff.faces(fr, max_faces=1)
            if faces:
                row["gend_logit"] = self._get("gend").score_faces([faces[0][2]])[0]
                row["face_bbox"] = faces[0][0]
                g_all.append(row["gend_logit"])
            rep["detail"]["frames"].append(row)
        feats = {**_agg(b_all, "video.bfree"), **_agg(c_all, "video.commfor"), **_agg(g_all, "video.gend")}
        if len(g_all) < max(3, len(frames) // 4):
            rep["warnings"].append(f"Gezicht slechts in {len(g_all)}/{len(frames)} frames gevonden.")
        if self.do_temporal:
            try:
                c = self._get("cadet").score_video(path)
                rep["detail"]["cadet"] = c
                feats["video.cadet.score"] = c["score"]
            except Exception as e:  # keep the rest of the analysis
                rep["warnings"].append(f"CaDet niet uitgevoerd: {e!r}")
            try:
                r = self._get("restrav").features(path)
                rep["detail"]["restrav"] = r
                feats.update(_finite(r, "video.restrav", RESTRAV_KEYS))
            except Exception as e:
                rep["warnings"].append(f"ReStraV niet uitgevoerd: {e!r}")
            if self.do_rhythm:
                try:
                    r = self._get("rhythm").score_video(path)
                    rep["detail"]["vae_rhythm"] = r
                    feats.update(_finite(r, "video.rhythm", ("ppk", "C4", "z_ppk")))
                except Exception as e:
                    rep["warnings"].append(f"VAE Rhythm niet uitgevoerd: {e!r}")
        if self.do_rppg:
            r = self._get("rppg").analyze(path)
            rep["detail"]["rppg"] = r
            if r.get("status") == "ok":
                feats.update(_finite(r, "video.rppg", RPPG_KEYS))
            else:
                rep["warnings"].append(f"rPPG niet beoordeeld: {r.get('status')}")
        if info.get("has_audio"):
            feats.update(self._audio_array(load_audio(path), rep, "video.audio"))
        return feats

    # main ---------------------------------------------------------------
    def analyze(self, path: str, case_id: str | None = None) -> dict:
        path = os.path.abspath(path)
        mt = media_type(path)
        rep = {
            "tool": f"dfdetect {__version__}",
            "case_id": case_id,
            "file": path,
            "sha256": file_sha256(path),
            "size_bytes": os.path.getsize(path),
            "analysed_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "host": {"python": platform.python_version(), "platform": platform.platform()},
            "media_type": mt,
            "warnings": [],
        }
        feats = {"image": self._image, "audio": self._audio, "video": self._video}[mt](path, rep)
        rep["features"] = feats
        rep["indicative_prob_fake_uncalibrated"] = {k: _sig(v) for k, v in feats.items()
                                                    if any(f".{fam}" in k for fam in LOGIT_FAMILIES) and "cadet" not in k}
        rep["models"] = [d.provenance() for d in self._d.values() if hasattr(d, "provenance")]
        rep["evaluation"] = self._evaluate(feats, mt, rep.get("condition", {}))
        return rep

    def _evaluate(self, feats, mt, condition=None):
        if not self.calib:
            return {"status": "ONGEKALIBREERD",
                    "note": "Geen LR gerapporteerd. Ruwe scores zijn geen bewijswaarde; kalibreer op een casus-relevante referentieset (dfdetect calibrate)."}
        group = (condition or {}).get("audio" if mt == "audio" else "video.audio")
        f = self.calib.get({k: v for k, v in feats.items() if k.startswith(mt)}, condition=group)
        if f is None:
            return {"status": "GEEN PASSENDE KALIBRATIE", "available": sorted(feats)}
        note = None
        if group and group not in ("clean", "unknown") and f.meta.get("condition") != group:
            note = (f"Opnameconditie '{group}', maar de gebruikte kalibratie is niet op die conditie gefit "
                    f"({f.meta.get('condition', 'alle condities samen')}). De LR kan dan verkeerd zijn; "
                    "kalibreer met `dfdetect calibrate --by-condition` op opnames onder dezelfde conditie.")
        x = np.array([[feats[k] for k in f.features]])
        ln = float(f.ln_lr(x)[0])
        l10 = ln / np.log(10)
        return {"status": "GEKALIBREERD", "calibration_file": self.calib_path, "features_used": f.features,
                "condition": group, "calibration_condition": f.meta.get("condition", "all"), "condition_note": note,
                "calibration_meta": f.meta, "log10_LR": round(l10, 3), "LR": float(10 ** l10),
                "LR_cap_log10": f.cap, "verbal": verbal_scale(l10),
                "hypotheses": {"Hp": "het materiaal is (deels) door AI gegenereerd of gemanipuleerd",
                               "Hd": "het materiaal is authentiek (camera/microfoon-opname zonder AI-manipulatie)"}}
