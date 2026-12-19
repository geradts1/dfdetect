"""DF Arena on MLAAD-tiny (EN: 64 TTS systems, DE: 15 systems incl. same-speaker TTS) vs M-AILABS bona fide.
Variants: original, phone channel (300-3400 Hz, 8 kHz, GSM 06.10 full-rate), and voice-message style (Opus 16 kbit/s)."""
import sys, json, subprocess, numpy as np, pandas as pd, imageio_ffmpeg
sys.path.insert(0, '..')
from dfdetect.backends.audio_dfarena import DFArenaDetector
FF = imageio_ffmpeg.get_ffmpeg_exe()
def dec(path, chain):
    if chain == 'orig':
        cmd = [FF, '-v', 'error', '-i', path, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-']
        return np.frombuffer(subprocess.run(cmd, capture_output=True).stdout, np.float32)
    if chain == 'phone':
        enc = [FF, '-v', 'error', '-i', path, '-ac', '1', '-af', 'highpass=f=300,lowpass=f=3400', '-ar', '8000', '-c:a', 'libgsm', '-f', 'gsm', '-']
    else:  # opus voice message
        enc = [FF, '-v', 'error', '-i', path, '-ac', '1', '-ar', '16000', '-c:a', 'libopus', '-b:a', '16k', '-f', 'ogg', '-']
    b = subprocess.run(enc, capture_output=True).stdout
    return np.frombuffer(subprocess.run([FF, '-v', 'error'] + (['-f', 'gsm', '-ar', '8000'] if chain == 'phone' else []) + ['-i', '-', '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'], input=b, capture_output=True).stdout, np.float32)
import glob, os
rows = json.load(open('../nltest/rows_real.json')) + [{'path': os.path.abspath(f), 'label': 1, 'system': os.path.basename(f).rsplit('_', 1)[0]} for f in sorted(glob.glob('../nltest/fake/*.wav'))]
d = DFArenaDetector('cpu'); out = []
for i, r in enumerate(rows):
    rec = dict(r)
    for ch in ['orig', 'phone', 'opus']:
        w = dec(r['path'], ch)
        rec[ch] = float(np.mean(d.score_audio(w)['logit'])) if len(w) > 8000 else np.nan
    out.append(rec)
    if i % 20 == 0: print(i, flush=True); pd.DataFrame(out).to_csv('./nl_scores.csv', index=False)
pd.DataFrame(out).to_csv('./nl_scores.csv', index=False); print('done')
