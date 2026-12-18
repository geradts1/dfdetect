import sys, json, io, os, time, numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, '..')
from dfdetect.backends.image_bfree import BFreeDetector
from dfdetect.media import load_image
rows = json.load(open('../imgtest/manifest.json'))
d = BFreeDetector('cpu'); out = []
def social(rgb):
    im = Image.fromarray(rgb); s = 1280 / max(im.size)
    if s < 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, 'JPEG', quality=75); return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert('RGB'))
for i, r in enumerate(rows):
    t = time.time(); rgb = load_image(r['path'])
    out.append({**r, 'bfree_orig': d.score_image(rgb), 'bfree_social': d.score_image(social(rgb)), 'sec': time.time() - t})
    if i % 10 == 0: print(i, r['group'], round(out[-1]['sec'], 1), flush=True); pd.DataFrame(out).to_csv('img_scores.csv', index=False)
pd.DataFrame(out).to_csv('img_scores.csv', index=False); print('done')
