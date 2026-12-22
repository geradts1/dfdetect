"""Acoustic-condition augmentation for training audio deepfake detectors.

Motivation (validation 19-12-2026): DF Arena separated Dutch TTS and voice
clones perfectly on clean audio (AUC 1.00) but dropped to 0.80 with noise +
reverberation and to 0.60 with noise + reverberation + GSM, where even real
speech scored as 'fake'. Training with the same degradations applied to BOTH
classes teaches the model that these conditions are not evidence of spoofing.

Each call draws a random chain; all transforms are label-independent.
"""
from __future__ import annotations

import random
import subprocess

import numpy as np

SR = 16000


def _ffmpeg():
    import os
    if os.environ.get("DFDETECT_FFMPEG"):  # e.g. system ffmpeg with AMR/GSM support on Colab
        return os.environ["DFDETECT_FFMPEG"]
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def pink_noise(n, rng):
    f = np.fft.rfft(rng.normal(size=n))
    f /= np.sqrt(np.arange(1, len(f) + 1))
    x = np.fft.irfft(f, n)
    return x / (x.std() + 1e-12)


def add_noise(x, rng, snr_db=None, noise_bank=None):
    snr_db = rng.uniform(5, 30) if snr_db is None else snr_db
    if noise_bank and rng.random() < 0.7:  # real ambient noise (e.g. MUSAN, DEMAND) if provided
        nz = noise_bank[rng.integers(len(noise_bank))]
        if len(nz) < len(x):
            nz = np.tile(nz, len(x) // len(nz) + 1)
        s = rng.integers(0, len(nz) - len(x) + 1)
        nz = nz[s:s + len(x)]
        nz = nz / (nz.std() + 1e-12)
    else:
        nz = pink_noise(len(x), rng) if rng.random() < 0.6 else rng.normal(size=len(x))
    return x + nz * x.std() / 10 ** (snr_db / 20)


def add_reverb(x, rng, rt60=None, rirs=None):
    if rirs and rng.random() < 0.7:  # measured room impulse responses if provided
        h = rirs[rng.integers(len(rirs))]
    else:
        rt60 = rng.uniform(0.15, 0.9) if rt60 is None else rt60
        t = np.arange(int(min(rt60, 1.0) * SR)) / SR
        h = rng.normal(size=len(t)) * np.exp(-6.9 * t / rt60)
        h[0] = 1.0
    h = h / np.sqrt((h ** 2).sum() + 1e-12)
    return np.convolve(x, h)[: len(x)]


_WARNED = set()


def _warn_once(name):
    if name not in _WARNED:
        _WARNED.add(name)
        import sys
        print(f"WARNING: codec '{name}' not available (ffmpeg {_ffmpeg()}); this degradation is skipped", file=sys.stderr, flush=True)


def _gsm_sox(x):
    """GSM 06.10 round trip with SoX (same 300-3400 Hz band limit and 8 kHz as the ffmpeg path)."""
    import shutil
    sox = shutil.which("sox")
    if not sox:
        return None
    enc = subprocess.run([sox, "-q", "-t", "f32", "-r", str(SR), "-c", "1", "-", "-t", "gsm", "-r", "8000", "-c", "1", "-",
                          "highpass", "300", "lowpass", "3400"], input=np.asarray(x, np.float32).tobytes(), capture_output=True)
    if enc.returncode or not enc.stdout:
        return None
    dec = subprocess.run([sox, "-q", "-t", "gsm", "-r", "8000", "-c", "1", "-", "-t", "f32", "-r", str(SR), "-"],
                         input=enc.stdout, capture_output=True)
    y = np.frombuffer(dec.stdout, np.float32)
    return y.copy() if len(y) else None


def codec(x, name):
    """Round-trip through a real codec with ffmpeg: gsm, amr (if available), opus, mp3, aac, mulaw."""
    ff = _ffmpeg()
    x = np.asarray(x, dtype=np.float32)
    if len(x) == 0:
        return x
    x = 0.9 * x / (np.abs(x).max() + 1e-9)
    if name == "gsm":
        enc_args, fmt_in, ar = ["-af", "highpass=f=300,lowpass=f=3400", "-ar", "8000", "-c:a", "libgsm", "-f", "gsm"], ["-f", "gsm", "-ar", "8000"], 8000
    elif name == "amr":
        enc_args, fmt_in, ar = ["-ar", "8000", "-c:a", "libopencore_amrnb", "-b:a", "7.95k", "-f", "amr"], ["-f", "amr"], 8000
    elif name == "opus":
        enc_args, fmt_in, ar = ["-c:a", "libopus", "-b:a", f"{random.choice([8, 12, 16, 24])}k", "-f", "ogg"], [], SR
    elif name == "mp3":
        enc_args, fmt_in, ar = ["-c:a", "libmp3lame", "-b:a", f"{random.choice([32, 64, 128])}k", "-f", "mp3"], [], SR
    elif name == "aac":
        enc_args, fmt_in, ar = ["-c:a", "aac", "-b:a", "48k", "-f", "adts"], [], SR
    elif name == "mulaw":
        enc_args, fmt_in, ar = ["-af", "lowpass=f=3400", "-ar", "8000", "-c:a", "pcm_mulaw", "-f", "wav"], [], 8000
    else:
        raise ValueError(name)
    enc = subprocess.run([ff, "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", *enc_args, "-"],
                         input=x.tobytes(), capture_output=True)
    if enc.returncode or not enc.stdout:
        if name == "gsm":  # e.g. HPC ffmpeg builds without libgsm: SoX has GSM 06.10 built in
            y = _gsm_sox(x)
            if y is not None:
                return y
        _warn_once(name)
        return x  # codec not available: skip (warned once)
    dec = subprocess.run([ff, "-v", "error", *fmt_in, "-i", "-", "-ar", str(SR), "-ac", "1", "-f", "f32le", "-"],
                         input=enc.stdout, capture_output=True).stdout
    y = np.frombuffer(dec, np.float32)
    return y if len(y) else x


def random_chain(x, rng=None, p_noise=0.5, p_reverb=0.4, p_codec=0.5, p_gain=0.5, noise_bank=None, rirs=None):
    """Apply a random, label-independent degradation chain. Returns (audio, list_of_steps)."""
    rng = rng or np.random.default_rng()
    steps, y = [], np.asarray(x, dtype=np.float64)
    if rng.random() < p_reverb:
        y = add_reverb(y, rng, rirs=rirs)
        steps.append("reverb")
    if rng.random() < p_noise:
        y = add_noise(y, rng, noise_bank=noise_bank)
        steps.append("noise")
    if rng.random() < p_codec:
        c = rng.choice(["gsm", "amr", "opus", "opus", "mp3", "aac", "mulaw"])
        y = codec(y, str(c))
        steps.append(str(c))
    if rng.random() < p_gain:
        y = y * 10 ** (rng.uniform(-20, 0) / 20)
        steps.append("gain")
    return np.asarray(y, dtype=np.float32), steps
