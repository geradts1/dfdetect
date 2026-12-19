import json, os, time, torchaudio as ta, soundfile as sf, numpy as np
from chatterbox.mtl_tts import ChatterboxMultilingualTTS, SUPPORTED_LANGUAGES
print('nl supported:', 'nl' in SUPPORTED_LANGUAGES, flush=True)
plan = json.load(open('plan.json'))
m = ChatterboxMultilingualTTS.from_pretrained(device='cpu')
raw = [d for d in os.listdir('real_raw')][0]
for i in range(15):
    ref = f"real_raw/{raw}/{plan['refs'][i]}"
    t = time.time()
    wav = m.generate(plan['texts'][40 + i], language_id='nl', audio_prompt_path=ref)
    ta.save(f'fake/chatterbox_clone_{i}.wav', wav, m.sr)
    print(i, round(time.time() - t), 's', flush=True)
