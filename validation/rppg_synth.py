"""Sanity check of the rPPG pipeline: take real face videos (AIGVDBench reals, re-encoded 480p),
inject a known pulse (amplitude a, HR h) into skin pixels only, re-encode with x264 CRF 18, and check
that the estimated HR matches h and the SNR rises with a."""
import json, sys, os, subprocess, numpy as np, av, cv2, imageio_ffmpeg
sys.path.insert(0, '..')
from dfdetect.backends.face_gend import FaceFinder
from dfdetect.backends.rppg import RPPGAnalyzer
FF = imageio_ffmpeg.get_ffmpeg_exe()
rows = [r for r in json.load(open('videos.json')) if r['label'] == 0 and r['face_px'] >= 150 and r['dur'] >= 6][:5]
an = RPPGAnalyzer(FaceFinder(), max_seconds=12)
os.makedirs('./synth', exist_ok=True)
res = []
for r in rows:
    with av.open(r['path']) as c:
        fps = float(c.streams.video[0].average_rate)
        frames = [f.to_ndarray(format='rgb24') for f in c.decode(video=0)][: int(12 * fps)]
    base = an.analyze(r['path'])
    for amp, hr in [(0.0, 0), (1.0, 72), (1.0, 96), (2.0, 84)]:
        out = f"./synth/{os.path.basename(r['path'])[:-4]}_a{amp}_hr{hr}.mp4"
        H, W = frames[0].shape[:2]
        p = subprocess.Popen([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(fps), '-i', '-',
                              '-c:v', 'libx264', '-crf', '18', '-pix_fmt', 'yuv420p', out], stdin=subprocess.PIPE)
        for i, f in enumerate(frames):
            ycc = cv2.cvtColor(f, cv2.COLOR_RGB2YCrCb)
            skin = ((ycc[..., 1] > 133) & (ycc[..., 1] < 173) & (ycc[..., 2] > 77) & (ycc[..., 2] < 127))[..., None]
            s = amp * np.sin(2 * np.pi * hr / 60 * i / fps)
            g = f.astype(np.float32) + skin * np.array([0.33, 0.77, 0.53]) * s   # pulse colour direction (green-dominant)
            p.stdin.write(np.clip(g, 0, 255).astype(np.uint8).tobytes())
        p.stdin.close(); p.wait()
        a = an.analyze(out)
        res.append({"video": os.path.basename(r['path'])[:30], "amp": amp, "hr_true": hr, **{k: a.get(k) for k in ["status", "hr_bpm", "snr_db", "roi_coherence", "roi_hr_spread_bpm", "face_minus_bg_snr_db"]}})
        print(res[-1], flush=True)
json.dump(res, open('rppg_synth.json', 'w'), indent=1, default=float)
