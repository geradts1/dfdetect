import sys, time, numpy as np, subprocess, imageio_ffmpeg, av, torch
sys.path.insert(0, '..')
from dfdetect.backends.temporal import VAERhythmScanner
from vae_rhythm.vaes import to_tensor, to_uint8
FF = imageio_ffmpeg.get_ffmpeg_exe()
src = '../vidtest/matched/real__8EYtbauBTU0_11_0to114.mp4'
subprocess.run([FF, '-v', 'error', '-y', '-i', src, '-vf', 'crop=192:192', '-frames:v', '48', '-c:v', 'libx264', '-crf', '18', '/tmp/r192.mp4'], check=True)
sc = VAERhythmScanner('cpu', short_side_cap=192); sc.ensure_loaded()
with av.open('/tmp/r192.mp4') as c:
    fr = np.stack([f.to_ndarray(format='rgb24') for f in c.decode(video=0)])[:45]
y = to_uint8(sc.vae.roundtrip(to_tensor(fr)))  # one VAE round trip of the whole clip (like a generated video)
y = y[0] if y.ndim == 5 else y
p = subprocess.Popen([FF, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '192x192', '-r', '25', '-i', '-', '-c:v', 'libx264', '-crf', '18', '/tmp/v192.mp4'], stdin=subprocess.PIPE)
p.stdin.write(np.ascontiguousarray(y).astype(np.uint8).tobytes()); p.stdin.close(); p.wait()
for f in ['/tmp/r192.mp4', '/tmp/v192.mp4']:
    t = time.time(); r = sc.score_video(f); print(f, {k: round(v, 3) for k, v in r.items()}, f'{time.time() - t:.0f}s', flush=True)
