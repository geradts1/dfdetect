import torch.jit as _j; _j.script = getattr(_j, "script", None) or (lambda f: f)
import csv, random, os, wave, json, numpy as np, soundfile as sf, torch
from huggingface_hub import hf_hub_download
rows = list(csv.reader(open('test.tsv'), delimiter='\t'))
random.seed(42)
by_sid = {}
for r in rows: by_sid.setdefault(r[0], []).append(r)
sids = sorted(by_sid); random.shuffle(sids)
real = [by_sid[s][0] for s in sids[:40]]          # 40 real clips, distinct sentences
texts = [by_sid[s][0][2] for s in sids[40:120]]    # other sentences for TTS
refs = [by_sid[s][0][1] for s in sids[120:160]]    # voice-cloning references (other speakers/sentences)
json.dump({'real': [r[1] for r in real], 'texts': texts, 'refs': refs}, open('plan.json', 'w'), ensure_ascii=False, indent=1)
os.makedirs('fake', exist_ok=True)
from piper import PiperVoice
voices = ['nl/nl_NL/mls/medium/nl_NL-mls-medium', 'nl/nl_NL/pim/medium/nl_NL-pim-medium', 'nl/nl_BE/nathalie/medium/nl_BE-nathalie-medium', 'nl/nl_BE/rdh/medium/nl_BE-rdh-medium']
k = 0
for v in voices:
    onnx = hf_hub_download('rhasspy/piper-voices', v + '.onnx'); hf_hub_download('rhasspy/piper-voices', v + '.onnx.json')
    pv = PiperVoice.load(onnx)
    for t in texts[k:k + 5]:
        out = f"fake/piper_{v.split('/')[2]}_{k}.wav"
        with wave.open(out, 'wb') as w: pv.synthesize_wav(t, w)
        k += 1
from transformers import VitsModel, AutoTokenizer
tok = AutoTokenizer.from_pretrained('facebook/mms-tts-nld'); m = VitsModel.from_pretrained('facebook/mms-tts-nld')
for i, t in enumerate(texts[20:35]):
    with torch.no_grad(): w = m(**tok(t.lower(), return_tensors='pt')).waveform[0].numpy()
    sf.write(f'fake/mms_nld_{i}.wav', w, m.config.sampling_rate)
print(sorted(os.listdir('fake'))[:3], len(os.listdir('fake')))
