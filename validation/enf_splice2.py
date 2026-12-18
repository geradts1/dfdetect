import sys, glob, numpy as np, soundfile as sf
sys.path.insert(0, '..')
from dfdetect.backends import enf as E
from dfdetect.metrics import report
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfiltfilt, hilbert
def pdisc(x, fs, f0, bw, block_s, med_s, edge_s=4.0):
    sos = butter(2, [(f0 - bw) / (fs / 2), (f0 + bw) / (fs / 2)], btype="band", output="sos")
    ph = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, x))))
    b = int(block_s * fs); n = (len(ph) - 1) // b
    inst = np.diff(ph[: n * b + 1]).reshape(n, b).sum(1) / (2 * np.pi * block_s)
    e = int(edge_s / block_s); inst = inst[e:-e]
    r = inst - median_filter(inst, size=int(med_s / block_s) | 1, mode="nearest")
    mad = np.median(np.abs(r - np.median(r))) * 1.4826 + 1e-12; k = int(np.argmax(np.abs(r)))
    return np.abs(r[k]) / mad, (k + e) * block_s
an = E.ENFAnalyzer(nominal=50.0)
R = '../ext/ENF-WHU-Dataset/ENF-WHU-Dataset/H1'
data = []
for f in sorted(glob.glob(R + '/*.wav'))[1::5][:24]:
    x, sr = sf.read(f); x = x if x.ndim == 1 else x.mean(1); x = x[:180 * sr]
    c = len(x) // 2; cut = int(10.37 * sr); sp = np.concatenate([x[:c], x[c + cut:]])
    xx, ss = an._prepare(x, sr), an._prepare(sp, sr)
    h = an.analyze(x, sr)['harmonic_used']
    data.append((xx, ss, 50.0 * h, c / sr))
for bw, blk, med in [(1.0, 0.02, 1.0), (0.3, 0.1, 5.0), (0.2, 0.2, 9.0), (0.1, 0.5, 15.0)]:
    y, s, loc = [], [], 0
    for xx, ss, f0, t in data:
        a = pdisc(xx, 1000, f0, bw, blk, med); b = pdisc(ss, 1000, f0, bw, blk, med)
        y += [0, 1]; s += [a[0], b[0]]; loc += abs(b[1] - t) < 2
    r = report(y, s); print(f'bw {bw} block {blk} med {med}: AUC {r["AUC"]:.3f} EER {r["EER"]:.3f} loc {loc}/{len(data)}', flush=True)
