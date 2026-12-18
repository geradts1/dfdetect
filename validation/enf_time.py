import sys, glob, os, json, re, numpy as np, soundfile as sf
sys.path.insert(0, '..')
from dfdetect.backends.enf import ENFAnalyzer
R = '../ext/ENF-WHU-Dataset/ENF-WHU-Dataset'
days = sorted(glob.glob(f'{R}/H1_ref_one_day/*.wav'))
ref_an = ENFAnalyzer(nominal=50.0, harmonics=(1,), fs_work=400)
rec_an = ENFAnalyzer(nominal=50.0)
cache, res = {}, []
for day in days[:6]:
    ids = re.findall(r'\d{3}', os.path.basename(day))
    ids = [f'{i:03d}' for i in range(int(ids[0]), int(ids[-1]) + 1)]
    x, sr = sf.read(day); dtr = np.array(ref_an.analyze(x, sr)['trace_hz'])
    for i in ids[:3]:
        if not os.path.exists(f'{R}/H1/{i}.wav'): continue
        rx, rsr = sf.read(f'{R}/H1_ref/{i}_ref.wav'); rtr = ref_an.analyze(rx, rsr)['trace_hz']
        truth = ENFAnalyzer.match_reference(rtr, dtr)
        a, asr = sf.read(f'{R}/H1/{i}.wav'); a = a if a.ndim == 1 else a.mean(1)
        tr = rec_an.analyze(a, asr)
        m = ENFAnalyzer.match_reference(tr['trace_hz'], dtr)
        res.append({'rec': i, 'dur_s': round(tr['duration_s']), 'snr_db': round(tr['snr_db'], 1), 'truth_offset_s': truth['offset_s'], 'est_offset_s': m['offset_s'], 'rho': round(m['rho'], 3), 'error_s': abs(m['offset_s'] - truth['offset_s'])})
        print(res[-1], flush=True)
json.dump(res, open('enf_time.json', 'w'), indent=1)
e = np.array([r['error_s'] for r in res]); print('correct within 5 s:', int((e <= 5).sum()), '/', len(e))
