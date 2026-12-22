"""Deterministic test conditions for audio robustness tests (22-12-2026).

Two kinds:
- conditions that resemble the fine-tuning augmentation (GSM, Opus, MP3, AAC, mu-law, pink/white noise,
  synthetic reverb), now at other levels/bitrates;
- conditions the fine-tuning never saw: Speex, G.722, G.726 codecs, 8 kHz resampling, packet loss,
  hard clipping and double compression.

Every condition is seeded from the file name (zlib.crc32), so scores are reproducible across runs and machines.
"""
import subprocess
import zlib

import numpy as np

from dfdetect.augment import _ffmpeg, add_noise, add_reverb, codec

SR = 16000


def _ff(x, enc_args, dec_in=(), sr_in=SR):
    """Round trip through ffmpeg with an arbitrary encoder; returns float32 at 16 kHz (or x on failure)."""
    ff = _ffmpeg()
    x = np.asarray(x, np.float32)
    if len(x) == 0:
        return x
    x = 0.9 * x / (np.abs(x).max() + 1e-9)
    enc = subprocess.run([ff, "-v", "error", "-f", "f32le", "-ar", str(sr_in), "-ac", "1", "-i", "-", *enc_args, "-"],
                         input=x.tobytes(), capture_output=True, stdin=None)
    if enc.returncode or not enc.stdout:
        raise RuntimeError(f"encoder failed: {enc_args}: {enc.stderr[-200:]!r}")
    dec = subprocess.run([ff, "-v", "error", *dec_in, "-i", "-", "-ar", str(SR), "-ac", "1", "-f", "f32le", "-"],
                         input=enc.stdout, capture_output=True).stdout
    y = np.frombuffer(dec, np.float32)
    if not len(y):
        raise RuntimeError(f"decoder failed: {enc_args}")
    return y.copy()


def opus(x, kbps):
    return _ff(x, ["-c:a", "libopus", "-b:a", f"{kbps}k", "-f", "ogg"])


def mp3(x, kbps):
    return _ff(x, ["-c:a", "libmp3lame", "-b:a", f"{kbps}k", "-f", "mp3"])


def aac(x, kbps):
    return _ff(x, ["-c:a", "aac", "-b:a", f"{kbps}k", "-f", "adts"])


def speex8(x):  # narrowband Speex, 8 kHz (VoIP); not in the fine-tuning augmentation
    return _ff(x, ["-ar", "8000", "-c:a", "libspeex", "-f", "ogg"])


def g722(x):  # wideband telephony (HD voice / DECT); not in the augmentation
    return _ff(x, ["-c:a", "g722", "-f", "matroska"])


def g726(x):  # 32 kbit/s ADPCM, 8 kHz (older telephony / voicemail); not in the augmentation
    return _ff(x, ["-ar", "8000", "-c:a", "g726", "-b:a", "32k", "-f", "wav"])


def resample8k(x):
    return _ff(x, ["-ar", "8000", "-c:a", "pcm_s16le", "-f", "wav"])


def packet_loss(x, rng, p=0.05, frame=320):
    y = np.array(x, np.float32)
    for i in range(0, len(y) - frame, frame):
        if rng.random() < p:
            y[i:i + frame] = 0
    return y


def clip(x, level=0.3):
    x = np.asarray(x, np.float32)
    m = np.abs(x).max() + 1e-9
    return np.clip(x / m, -level, level) / level * 0.9


def white_noise(x, rng, snr_db):
    x = np.asarray(x, np.float64)
    return x + rng.normal(size=len(x)) * x.std() / 10 ** (snr_db / 20)


CONDITIONS = {
    # resembling the augmentation
    "orig": lambda w, r: w,
    "gsm": lambda w, r: codec(w, "gsm"),
    "mulaw": lambda w, r: codec(w, "mulaw"),
    "opus_8k": lambda w, r: opus(w, 8),
    "opus_24k": lambda w, r: opus(w, 24),
    "mp3_32k": lambda w, r: mp3(w, 32),
    "aac_48k": lambda w, r: aac(w, 48),
    "noise_20dB": lambda w, r: add_noise(w, r, snr_db=20),
    "noise_10dB": lambda w, r: add_noise(w, r, snr_db=10),
    "noise_5dB": lambda w, r: add_noise(w, r, snr_db=5),
    "reverb_0.3": lambda w, r: add_reverb(w, r, rt60=0.3),
    "reverb_0.8": lambda w, r: add_reverb(w, r, rt60=0.8),
    "noise_reverb_gsm": lambda w, r: codec(add_noise(add_reverb(w, r, rt60=0.3), r, snr_db=15), "gsm"),
    # not in the augmentation
    "speex_8k": lambda w, r: speex8(w),
    "g722": lambda w, r: g722(w),
    "g726": lambda w, r: g726(w),
    "resample_8k": lambda w, r: resample8k(w),
    "packet_loss_5pct": lambda w, r: packet_loss(w, r),
    "clipping": lambda w, r: clip(w),
    "opus_then_mp3": lambda w, r: mp3(opus(w, 16), 64),
    "noise_white_10dB_g726": lambda w, r: g726(white_noise(w, r, 10)),
}
UNSEEN = ["speex_8k", "g722", "g726", "resample_8k", "packet_loss_5pct", "clipping", "opus_then_mp3",
          "noise_white_10dB_g726"]


def seeded_rng(name: str, cond: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{name}|{cond}".encode()))


def apply(w, name, cond):
    return np.asarray(CONDITIONS[cond](w, seeded_rng(name, cond)), np.float32)
