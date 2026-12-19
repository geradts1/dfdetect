import sys, subprocess, numpy as np, pandas as pd, imageio_ffmpeg
sys.path.insert(0, '..')
from dfdetect.backends.audio_dfarena import DFArenaDetector
from dfdetect.media import load_audio
FF = imageio_ffmpeg.get_ffmpeg_exe(); rng = np.random.default_rng(0)
def pink(n):
    w = rng.normal(size=n); f = np.fft.rfft(w); f /= np.sqrt(np.arange(1, len(f) + 1)); x = np.fft.irfft(f, n); return x / x.std()
t = np.arange(int(0.4 * 16000)) / 16000
rir = rng.normal(size=len(t)) * np.exp(-6.9 * t / 0.3); rir[0] = 1.0; rir /= np.sqrt((rir ** 2).sum())
def launder(w, gsm=True):
    y = np.convolve(w, rir)[: len(w)]
    y = y + pink(len(y)) * y.std() / 10 ** (15 / 20)
    y = (0.5 * y / (np.abs(y).max() + 1e-9)).astype(np.float32)
    if not gsm: return y
    enc = subprocess.run([FF, '-v', 'error', '-f', 'f32le', '-ar', '16000', '-ac', '1', '-i', '-', '-af', 'highpass=f=300,lowpass=f=3400', '-ar', '8000', '-c:a', 'libgsm', '-f', 'gsm', '-'], input=y.tobytes(), capture_output=True).stdout
    return np.frombuffer(subprocess.run([FF, '-v', 'error', '-f', 'gsm', '-ar', '8000', '-i', '-', '-ar', '16000', '-ac', '1', '-f', 'f32le', '-'], input=enc, capture_output=True).stdout, np.float32)
d = pd.read_csv('nl_scores.csv'); det = DFArenaDetector('cpu'); a, b = [], []
for p in d.path:
    w = load_audio(p); a.append(float(np.mean(det.score_audio(launder(w, False))['logit']))); b.append(float(np.mean(det.score_audio(launder(w, True))['logit'])))
d['noise_reverb'] = a; d['noise_reverb_gsm'] = b; d.to_csv('nl_scores.csv', index=False); print('done')
