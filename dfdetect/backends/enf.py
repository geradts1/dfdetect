"""Electrical Network Frequency (ENF) analysis.

Mains-powered recording environments imprint the grid frequency (nominal
50 Hz in Europe, 60 Hz in the Americas) and its harmonics on audio
(electromagnetic hum) and on video (light flicker). The frequency wanders
by tens of mHz in a way that is the same across a synchronous grid, so a
genuine recording carries a continuous, physically plausible ENF trace that
is consistent across harmonics and - with a grid reference - matches the
claimed recording time.

Relevance for deepfakes / manipulation:
  * TTS / voice conversion / AI video audio typically has NO ENF, or an
    implausible one (e.g. a perfectly constant tone added as "room noise").
  * Splicing or insertion breaks the continuity of the ENF trace and of the
    phase of the ENF tone (Rodriguez, Apolinario & Biscainho, 2010).
  * A reference database (ENTSO-E / national TSO or an own grid recorder)
    allows timestamp verification.

Absence of ENF is weak evidence on its own: battery devices outdoors and
strong denoising (e.g. most smartphone call/voice-memo pipelines) remove it.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt


def _peak_interp(mag, k):
    """Quadratic interpolation of a spectral peak (log magnitude) -> fractional bin offset."""
    if k <= 0 or k >= len(mag) - 1:
        return 0.0
    a, b, c = np.log(mag[k - 1] + 1e-20), np.log(mag[k] + 1e-20), np.log(mag[k + 1] + 1e-20)
    d = a - 2 * b + c
    return 0.0 if d == 0 else 0.5 * (a - c) / d


def stft_trace(x, fs, f0, win_s=8.0, hop_s=1.0, half_bw=0.5, nfft_mult=4):
    """ENF trace around f0: per frame peak frequency (Hz) and local SNR (dB)."""
    w = int(win_s * fs)
    h = int(hop_s * fs)
    nfft = int(2 ** np.ceil(np.log2(w * nfft_mult)))
    win = np.hanning(w)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    band = (f >= f0 - half_bw) & (f <= f0 + half_bw)
    ring = ((f >= f0 - 2.0) & (f < f0 - 1.0)) | ((f > f0 + 1.0) & (f <= f0 + 2.0))
    fb = f[band]
    tr, snr = [], []
    for s in range(0, len(x) - w + 1, h):
        X = np.abs(np.fft.rfft(x[s:s + w] * win, nfft))
        mb = X[band]
        k = int(np.argmax(mb))
        tr.append(fb[k] + _peak_interp(mb, k) * (f[1] - f[0]))
        snr.append(10 * np.log10(mb[k] ** 2 / (np.median(X[ring] ** 2) + 1e-20)))
    return np.asarray(tr), np.asarray(snr)


def phase_discontinuity(x, fs, f0, bw=0.2, block_s=0.2, edge_s=4.0, median_s=9.0):
    """Splice indicator in the spirit of Rodriguez et al. (2010): instantaneous frequency of the
    narrow-band ENF tone, averaged in blocks; the slow grid wander is removed with a median
    filter and the largest residual spike is expressed as a robust z-score. An edit that cuts the
    recording produces a phase step, i.e. a spike. Returns (z, time_s).

    Validated 2026-12-18 on 24 ENF-WHU recordings with a 10.37 s cut: AUC 0.62, cut localised
    within 2 s in 9/24. Reliable only for strong ENF (SNR > ~35 dB); treat as indicative."""
    from scipy.ndimage import median_filter

    sos = butter(2, [(f0 - bw) / (fs / 2), (f0 + bw) / (fs / 2)], btype="band", output="sos")
    y = sosfiltfilt(sos, x)
    ph = np.unwrap(np.angle(hilbert(y)))
    b = max(int(block_s * fs), 1)
    n = (len(ph) - 1) // b
    if n < 10:
        return np.nan, np.nan
    inst = np.diff(ph[: n * b + 1]).reshape(n, b).sum(1) / (2 * np.pi * block_s)  # Hz per block
    e = int(edge_s / block_s)
    inst = inst[e:-e] if len(inst) > 2 * e + 10 else inst
    resid = inst - median_filter(inst, size=max(int(median_s / block_s) | 1, 3), mode="nearest")
    mad = np.median(np.abs(resid - np.median(resid))) * 1.4826 + 1e-12
    k = int(np.argmax(np.abs(resid)))
    return float(np.abs(resid[k]) / mad), float((k + e) * block_s)


class ENFAnalyzer:
    name = "enf_stft_phase"
    paper = ("Grigoras 2005/2007 (ENF criterion); Rodriguez, Apolinario & Biscainho, IEEE TIFS 2010 (phase "
             "discontinuity); Hua et al., IEEE TIFS 2021 (harmonic selection, ENF-WHU)")

    def __init__(self, nominal: float | None = 50.0, harmonics=(1, 2, 3, 4), fs_work: int = 1000):
        self.nominal, self.harm, self.fs = nominal, harmonics, fs_work

    def provenance(self):
        return {"name": self.name, "modality": "audio", "paper": self.paper, "licence": "own implementation", "weights": None}

    def _prepare(self, wav, sr):
        g = np.gcd(int(sr), self.fs)
        x = resample_poly(np.asarray(wav, dtype=np.float64), self.fs // g, int(sr) // g)
        return x - x.mean()

    def detect_nominal(self, x):
        """Choose 50 vs 60 Hz. Evidence per candidate = best median SNR over harmonics plus a
        smoothness bonus: a genuine grid trace moves slowly (steps < 10 mHz/s), whereas a
        random spectral peak in an empty band jumps around."""
        seg = x[: int(min(len(x), 240 * self.fs))]

        def energy(f0):
            best = -99.0
            for h in self.harm:
                if f0 * h + 2.5 >= self.fs / 2:
                    continue
                tr, s = stft_trace(seg, self.fs, f0 * h, win_s=8, hop_s=2)
                if len(s) < 3:
                    continue
                smooth = float(np.mean(np.abs(np.diff(tr / h)) < 0.01))
                best = max(best, float(np.median(s)) + 10.0 * smooth)
            return best

        e50, e60 = energy(50.0), energy(60.0)
        return (50.0 if e50 >= e60 else 60.0), {"50": e50, "60": e60}

    def analyze(self, wav: np.ndarray, sr: int) -> dict:
        x = self._prepare(wav, sr)
        dur = len(x) / self.fs
        if dur < 16:
            return {"status": "te kort voor ENF (<16 s)", "duration_s": dur}
        f0, nom_e = (self.nominal, None) if self.nominal else self.detect_nominal(x)
        per = {}
        for h in self.harm:
            if f0 * h + 2.5 >= self.fs / 2:
                continue
            tr, snr = stft_trace(x, self.fs, f0 * h)
            per[h] = {"trace": tr / h, "snr": snr}
        # pick harmonics with usable SNR; combine with SNR weights (harmonic combining)
        med = {h: float(np.median(v["snr"])) for h, v in per.items()}
        best = max(med, key=med.get)
        good = [h for h in per if med[h] >= max(6.0, med[best] - 6)]
        if not good:
            good = [best]
        W = np.stack([10 ** (per[h]["snr"] / 10) for h in good])
        T = np.stack([per[h]["trace"] for h in good])
        trace = (W * T).sum(0) / W.sum(0)
        dev = (trace - f0) * 1000  # mHz
        d1 = np.diff(dev)
        mad = np.median(np.abs(d1 - np.median(d1))) + 1e-6
        # harmonic agreement: correlation of normalised traces of the two strongest harmonics
        hs = sorted(per, key=lambda h: -med[h])[:2]
        harm_corr = np.nan
        if len(hs) == 2:
            a, b = per[hs[0]]["trace"], per[hs[1]]["trace"]
            if a.std() > 0 and b.std() > 0:
                harm_corr = float(np.corrcoef(a, b)[0, 1])
        jump_z, jump_t = phase_discontinuity(x, self.fs, f0 * best)
        return {
            "status": "ok",
            "nominal_hz": f0,
            "nominal_evidence_db": nom_e,
            "duration_s": dur,
            "harmonic_used": best,
            "harmonics_combined": good,
            "snr_db": med[best],
            "snr_db_per_harmonic": med,
            "harmonic_corr": harm_corr,
            "std_mHz": float(dev.std()),
            "range_mHz": float(dev.max() - dev.min()),
            "max_abs_dev_mHz": float(np.abs(dev).max()),
            "max_step_z": float(np.abs(d1).max() / (1.4826 * mad)) if len(d1) else np.nan,
            "phase_jump_z": jump_z,
            "phase_jump_at_s": jump_t,
            "phase_jump_note": ("indicatief; alleen betrouwbaar bij sterke ENF (SNR > ~35 dB). Validatie ENF-WHU: AUC 0,62"
                                if med[best] < 35 else "sterke ENF: fase-analyse bruikbaar"),
            "plausible_grid": bool(np.abs(dev).max() < 200 and dev.std() > 0.5),
            "trace_hz": trace.round(5).tolist(),
            "trace_hop_s": 1.0,
        }

    @staticmethod
    def match_reference(trace_hz, ref_hz, hop_s=1.0, ref_step_s=1.0, max_lag_s=None):
        """Normalised cross-correlation of an extracted ENF trace against a reference ENF series
        (same sampling, e.g. 1 value/s). Returns best offset (s from reference start) and rho."""
        t = np.asarray(trace_hz, float)
        r = np.asarray(ref_hz, float)
        step = int(round(hop_s / ref_step_s))
        if step > 1:
            r = r[::step]
        n = len(t)
        t = (t - t.mean()) / (t.std() + 1e-12)
        best, rho = 0, -1.0
        lags = range(0, len(r) - n + 1) if max_lag_s is None else range(0, min(len(r) - n + 1, int(max_lag_s / hop_s) + 1))
        for L in lags:
            seg = r[L:L + n]
            s = seg.std()
            if s == 0:
                continue
            c = float(np.dot(t, (seg - seg.mean()) / s) / n)
            if c > rho:
                best, rho = L, c
        return {"offset_s": best * hop_s, "rho": rho}


def video_flicker_enf(frames_mean_luma: np.ndarray, fps: float, nominal: float = 50.0) -> dict:
    """Experimental: aliased light flicker (2 x nominal) in the per-frame mean luminance of a
    global-shutter-like capture. Alias = |2*f0 - k*fps|. Not informative when the alias is ~0 Hz
    (e.g. 25 fps under 50 Hz mains)."""
    f_fl = 2 * nominal
    k = np.round(f_fl / fps)
    alias = abs(f_fl - k * fps)
    out = {"alias_hz": float(alias), "fps": fps}
    if alias < 0.5 or alias > fps / 2 - 0.3 or len(frames_mean_luma) < fps * 10:
        out["status"] = "niet bruikbaar (alias ~0 of te kort)"
        return out
    x = np.asarray(frames_mean_luma, float)
    x = x - np.convolve(x, np.ones(int(fps)) / int(fps), mode="same")
    tr, snr = stft_trace(x, fps, alias, win_s=8, hop_s=1, half_bw=0.4)
    out.update({"status": "ok", "snr_db": float(np.median(snr)), "trace_alias_hz": tr.round(4).tolist()})
    return out
