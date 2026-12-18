import glob, os, subprocess, json, sys, numpy as np, av, cv2
sys.path.insert(0,'..')
from dfdetect.backends.face_gend import FaceFinder
import imageio_ffmpeg
FF = imageio_ffmpeg.get_ffmpeg_exe()
ff = FaceFinder()
rows = []
for src, lab in [(f, 0) for f in glob.glob('real/*.mp4') + glob.glob('pool_real/*.mp4')] + [(f, 1) for f in glob.glob('fake/*.mp4') + glob.glob('pool_fake/*.mp4')]:
    out = f"matched/{'real' if lab == 0 else 'fake'}__{os.path.basename(src)}"
    if not os.path.exists(out):
        r = subprocess.run([FF, '-v', 'error', '-y', '-i', src, '-vf', "scale='if(gt(iw,ih),-2,480)':'if(gt(iw,ih),480,-2)'",
                            '-c:v', 'libx264', '-crf', '23', '-preset', 'veryfast', '-c:a', 'aac', '-b:a', '128k', out], capture_output=True)
        if r.returncode: print('fail', src, r.stderr[-200:]); continue
    with av.open(out) as c:
        vs = c.streams.video[0]; n = vs.frames; fps = float(vs.average_rate); has_a = len(c.streams.audio) > 0
        dur = float(vs.duration * vs.time_base) if vs.duration else c.duration / 1e6
        c.seek(int(dur / 2 / vs.time_base), stream=vs)
        fr = next(c.decode(video=0)).to_ndarray(format='rgb24')
    faces = ff.faces(fr, min_size=1, max_faces=1)
    fsz = int(min(faces[0][0][2] - faces[0][0][0], faces[0][0][3] - faces[0][0][1])) if faces else 0
    rows.append({"path": os.path.abspath(out), "label": lab, "group": os.path.basename(src).split('_')[1] if lab else 'real',
                 "fps": fps, "dur": dur, "audio": has_a, "face_px": fsz})
json.dump(rows, open('./videos.json', 'w'), indent=1)
import collections
print(len(rows), collections.Counter((r['label'], r['face_px'] >= 60) for r in rows))
