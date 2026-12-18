import sys, glob, os, json, numpy as np, soundfile as sf
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, '..')
from dfdetect.backends.enf import ENFAnalyzer
R = '../ext/ENF-WHU-Dataset/ENF-WHU-Dataset'
def run(args):
    path, label = args
    x, sr = sf.read(path)
    if x.ndim > 1: x = x.mean(1)
    a = ENFAnalyzer(nominal=50.0).analyze(x, sr)
    out = {"file": os.path.basename(path), "label": label, **{k: a.get(k) for k in ["status","nominal_hz","snr_db","harmonic_corr","std_mHz","max_abs_dev_mHz","max_step_z","phase_jump_z","plausible_grid","harmonic_used","duration_s"]}}
    if label == 1 and a.get("status") == "ok":
        rx, rsr = sf.read(f"{R}/H1_ref/{os.path.basename(path)[:-4]}_ref.wav")
        ra = ENFAnalyzer(nominal=50.0, harmonics=(1,)).analyze(rx, rsr)
        t, r = np.array(a["trace_hz"]), np.array(ra["trace_hz"])
        n = min(len(t), len(r)); t, r = t[:n], r[:n]
        out["ref_rho"] = float(np.corrcoef(t, r)[0, 1]); out["ref_rmse_mHz"] = float(np.sqrt(np.mean((t - r) ** 2)) * 1000)
    return out
if __name__ == "__main__":
    items = [(f, 0) for f in sorted(glob.glob(f"{R}/H0/[0-9]*.wav"))] + [(f, 1) for f in sorted(glob.glob(f"{R}/H1/*.wav"))[::2]]
    with ProcessPoolExecutor(2) as ex:
        res = list(ex.map(run, items))
    json.dump(res, open("./enf_whu_50.json", "w"), indent=1, default=float)
    print("done", len(res))
