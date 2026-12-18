import sys, glob, json, numpy as np, soundfile as sf
sys.path.insert(0, '..')
from dfdetect.backends.enf import ENFAnalyzer
from dfdetect.metrics import report
R = '../ext/ENF-WHU-Dataset/ENF-WHU-Dataset/H1'
an = ENFAnalyzer(nominal=50.0); y, s, hit = [], [], 0
files = sorted(glob.glob(R + '/*.wav'))[1::5][:24]
for f in files:
    x, sr = sf.read(f); x = x if x.ndim == 1 else x.mean(1)
    x = x[: 180 * sr]                      # first 3 minutes
    c = len(x) // 2; cut = int(10.37 * sr)  # remove 10.37 s in the middle (non-integer number of ENF cycles)
    sp = np.concatenate([x[:c], x[c + cut:]])
    a, b = an.analyze(x, sr), an.analyze(sp, sr)
    y += [0, 1]; s += [a['phase_jump_z'], b['phase_jump_z']]
    hit += abs(b['phase_jump_at_s'] - c / sr) < 1.0
    print(f[-7:], 'snr %.1f' % a['snr_db'], 'clean z %.1f' % a['phase_jump_z'], 'spliced z %.1f at %.1f (true %.1f)' % (b['phase_jump_z'], b['phase_jump_at_s'], c / sr), flush=True)
r = report(y, s); print('AUC %.3f EER %.3f  localised within 1 s: %d/%d' % (r['AUC'], r['EER'], hit, len(files)))
json.dump({'y': y, 's': s, 'auc': r['AUC'], 'eer': r['EER'], 'loc': hit, 'n': len(files)}, open('enf_splice.json', 'w'))
