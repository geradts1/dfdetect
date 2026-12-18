"""Remote photoplethysmography (rPPG) - physiological consistency of a face.

A real face in a camera recording carries a weak, *spatially coherent*
periodic colour change from the blood volume pulse: the same heart rate
(0.7-3.5 Hz) appears simultaneously on forehead and both cheeks, is
plausible over time, and is absent from the background. Face swaps,
reenactment and fully generated faces usually break one or more of these
properties (cf. FakeCatcher, DeepFakesON-Phys and later work).

Method (training-free, explainable):
  * dense frames (native fps) for up to `max_seconds`, RetinaFace + 5-point
    landmarks every `det_every` frames, linear interpolation in between;
  * three skin ROIs (forehead, left cheek, right cheek) defined from the
    landmarks + one background ROI; YCrCb skin mask;
  * POS (Wang et al., 2017) per ROI, band-pass 0.7-3.5 Hz;
  * features: pulse SNR (de Haan), HR agreement and signal coherence across
    ROIs, temporal HR stability, and face-vs-background SNR contrast.

All features are *evidence of a physiological signal*; their direction and
weight are learned by the logistic fuser on reference data. Absent pulse
is NOT proof of manipulation (strong compression, low light, make-up,
small faces and motion all suppress it).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, welch

LO, HI = 0.7, 3.5  # Hz (42-210 bpm)


def pos(rgb: np.ndarray, fs: float, win_s: float = 1.6) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (Wang, den Brinker, Stuijk, de Haan 2017). rgb: (N,3) means."""
    N = len(rgb)
    w = max(int(win_s * fs), 2)
    H = np.zeros(N)
    P = np.array([[0, 1, -1], [-2, 1, 1]], dtype=float)
    for n in range(N - w + 1):
        C = rgb[n:n + w].T
        Cn = C / (C.mean(axis=1, keepdims=True) + 1e-9)
        S = P @ Cn
        h = S[0] + (S[0].std() / (S[1].std() + 1e-9)) * S[1]
        H[n:n + w] += h - h.mean()
    return H


def bandpass(x, fs, lo=LO, hi=HI):
    b, a = butter(3, [lo / (fs / 2), min(hi / (fs / 2), 0.99)], btype="band")
    return filtfilt(b, a, x, padlen=min(len(x) - 1, 3 * max(len(a), len(b))))


def spectrum(x, fs):
    f, p = welch(x, fs=fs, nperseg=min(len(x), int(fs * 8)), nfft=max(2048, int(fs * 60)))
    m = (f >= LO) & (f <= HI)
    return f[m], p[m]


def snr_db(x, fs) -> tuple[float, float]:
    """de Haan & Jeanne (2013) SNR: power at HR peak and 1st harmonic (+-0.1 Hz) vs rest of band."""
    f, p = welch(x, fs=fs, nperseg=min(len(x), int(fs * 8)), nfft=max(2048, int(fs * 60)))
    band = (f >= LO) & (f <= min(2 * HI, fs / 2 - 0.1))
    fb, pb = f[band], p[band]
    inb = (fb <= HI)
    hr = fb[inb][np.argmax(pb[inb])]
    sig = (np.abs(fb - hr) <= 0.1) | (np.abs(fb - 2 * hr) <= 0.2)
    return float(10 * np.log10(pb[sig].sum() / (pb[~sig].sum() + 1e-12) + 1e-12)), float(hr * 60)


def _rois(lm: np.ndarray, shape) -> dict:
    """lm: 5x2 (l-eye, r-eye, nose, l-mouth, r-mouth) in image coords -> ROI boxes (x0,y0,x1,y1)."""
    le, re_, no, lmth, rmth = lm
    eye_d = np.linalg.norm(re_ - le)
    cx = (le[0] + re_[0]) / 2
    ey = min(le[1], re_[1])
    H, W = shape[:2]
    boxes = {
        "forehead": (cx - 0.45 * eye_d, ey - 0.75 * eye_d, cx + 0.45 * eye_d, ey - 0.3 * eye_d),
        "cheek_l": (le[0] - 0.35 * eye_d, no[1] - 0.15 * eye_d, le[0] + 0.15 * eye_d, lmth[1] - 0.05 * eye_d),
        "cheek_r": (re_[0] - 0.15 * eye_d, no[1] - 0.15 * eye_d, re_[0] + 0.35 * eye_d, rmth[1] - 0.05 * eye_d),
        # large ROI for the main pulse estimate (skin-masked; eyes are excluded by the skin mask mostly)
        "face": (le[0] - 0.4 * eye_d, ey - 0.7 * eye_d, re_[0] + 0.4 * eye_d, (lmth[1] + rmth[1]) / 2),
    }
    # background: same height as the face, beside it on the side with more room
    side = -1 if cx > W / 2 else 1
    bx = cx + side * 2.2 * eye_d
    boxes["background"] = (bx - 0.5 * eye_d, ey - 0.5 * eye_d, bx + 0.5 * eye_d, ey + 0.5 * eye_d)
    out = {}
    for k, (x0, y0, x1, y1) in boxes.items():
        x0, x1 = int(np.clip(x0, 0, W - 1)), int(np.clip(x1, 1, W))
        y0, y1 = int(np.clip(y0, 0, H - 1)), int(np.clip(y1, 1, H))
        if x1 - x0 >= 3 and y1 - y0 >= 3:
            out[k] = (x0, y0, x1, y1)
    return out


def _mean_rgb(frame, box, skin=True):
    import cv2

    x0, y0, x1, y1 = box
    patch = frame[y0:y1, x0:x1]
    if skin:
        ycc = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)
        m = (ycc[..., 1] > 133) & (ycc[..., 1] < 173) & (ycc[..., 2] > 77) & (ycc[..., 2] < 127)
        if m.sum() > 0.2 * m.size:
            return patch[m].reshape(-1, 3).mean(0)
    return patch.reshape(-1, 3).mean(0)


def read_dense(path: str, max_seconds: float = 20.0, max_side: int = 720):
    """Consecutive frames from the middle of the video (native fps), downscaled for speed."""
    import av
    import cv2

    with av.open(path) as c:
        vs = c.streams.video[0]
        fps = float(vs.average_rate)
        dur = float(vs.duration * vs.time_base) if vs.duration else c.duration / 1e6
        start = max(0.0, dur / 2 - max_seconds / 2)
        if start > 0:
            c.seek(int(start / vs.time_base), stream=vs)
        frames = []
        for fr in c.decode(video=0):
            if fr.time is not None and fr.time < start:
                continue
            im = fr.to_ndarray(format="rgb24")
            s = max_side / max(im.shape[:2])
            if s < 1:
                im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
            frames.append(im)
            if len(frames) >= int(max_seconds * fps):
                break
    return frames, fps


class RPPGAnalyzer:
    name = "rppg_pos"
    paper = "Wang et al., Algorithmic Principles of Remote PPG (POS), IEEE TBME 2017; de Haan & Jeanne 2013"

    def __init__(self, face_finder=None, det_every: int = 5, max_seconds: float = 20.0, min_face_px: int = 100, mains: float = 50.0):
        self.ff, self.det_every, self.max_s, self.min_face = face_finder, det_every, max_seconds, min_face_px
        self.mains = mains or 50.0

    def provenance(self):
        return {"name": self.name, "modality": "video", "paper": self.paper, "licence": "own implementation", "weights": None}

    def analyze(self, path: str) -> dict:
        frames, fps = read_dense(path, self.max_s)
        if len(frames) < 4 * fps:
            return {"status": "te kort (<4 s)"}
        from .enf import video_flicker_enf
        flicker = video_flicker_enf(np.array([f.mean() for f in frames]), fps, self.mains)
        # landmarks on a subset, interpolate in between
        keys, lms, sizes = [], [], []
        for i in range(0, len(frames), self.det_every):
            bgr = frames[i][..., ::-1].copy()
            det, kps = self.ff.model.detect(bgr)
            if det is not None and len(det):
                j = int(np.argmax((det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])))
                if min(det[j, 2] - det[j, 0], det[j, 3] - det[j, 1]) >= 40:
                    keys.append(i)
                    lms.append(kps[j])
                    sizes.append(float(det[j, 2] - det[j, 0]))
        if len(keys) < 0.6 * len(range(0, len(frames), self.det_every)):
            return {"status": f"gezicht in te weinig frames ({len(keys)} detecties)", "flicker_enf_experimental": flicker}
        if np.median(sizes) < self.min_face:
            return {"status": f"gezicht te klein voor rPPG ({np.median(sizes):.0f} px < {self.min_face} px)", "face_px": float(np.median(sizes)),
                    "flicker_enf_experimental": flicker}
        keys, lms = np.asarray(keys), np.asarray(lms)
        lo, hi = keys.min(), keys.max()
        frames = frames[lo:hi + 1]
        t = np.arange(lo, hi + 1)
        L = np.stack([np.stack([np.interp(t, keys, lms[:, p, q]) for q in range(2)], -1) for p in range(5)], 1)
        sig = {k: [] for k in ("face", "forehead", "cheek_l", "cheek_r", "background")}
        for fr, lm in zip(frames, L):
            boxes = _rois(lm, fr.shape)
            for k in sig:
                sig[k].append(_mean_rgb(fr, boxes[k], skin=(k != "background")) if k in boxes else np.full(3, np.nan))
        out, pulses = {"fps": fps, "seconds": len(frames) / fps, "face_px": float(np.median(sizes)),
                       "flicker_enf_experimental": flicker}, {}
        for k, v in sig.items():
            v = np.asarray(v, dtype=float)
            if np.isnan(v).mean() > 0.2:
                continue
            v = np.where(np.isnan(v), np.nanmean(v, 0), v)
            pulses[k] = bandpass(pos(v, fps), fps)
        skin = [k for k in ("forehead", "cheek_l", "cheek_r") if k in pulses]
        if len(skin) < 2:
            out["status"] = "onvoldoende huid-ROI's"
            return out
        snrs, hrs = {}, {}
        for k in pulses:
            snrs[k], hrs[k] = snr_db(pulses[k], fps)
        face = pulses["face"] if "face" in pulses else np.mean([pulses[k] / (pulses[k].std() + 1e-9) for k in skin], 0)
        f_snr, f_hr = snr_db(face, fps)
        # HR stability over 6 s windows, hop 2 s
        w, h = int(6 * fps), int(2 * fps)
        win_hr = [snr_db(face[s:s + w], fps)[1] for s in range(0, len(face) - w + 1, h)] if len(face) >= w + 2 * h else []
        C = np.corrcoef(np.stack([pulses[k] for k in skin]))
        out.update({
            "status": "ok",
            "hr_bpm": f_hr,
            "snr_db": f_snr,
            "roi_coherence": float(C[np.triu_indices(len(skin), 1)].mean()),
            "roi_hr_spread_bpm": float(np.std([hrs[k] for k in skin])),
            "hr_stability_bpm": float(np.std(win_hr)) if len(win_hr) >= 3 else np.nan,  # needs >= 10 s
            "face_minus_bg_snr_db": float(f_snr - snrs["background"]) if "background" in snrs else np.nan,
            "per_roi": {k: {"snr_db": snrs[k], "hr_bpm": hrs[k]} for k in snrs},
            "pulse_trace": face[:: max(1, int(fps / 10))].round(3).tolist(),  # ~10 Hz for plotting
        })
        return out
