# Snellius: robuuste audio-fine-tune

1. Eenmalig (loginnode): `python -m venv $WORK/venv && source $WORK/venv/bin/activate && pip install -e $WORK/dfdetect piper-tts` en, in een aparte venv, `pip install chatterbox-tts`.
2. Data (GPU-job of interactief): `python scripts/snellius/prepare_audio_data.py --out $WORK/audio_data` en daarna `python scripts/snellius/run_chatterbox.py --out $WORK/audio_data --n 600` in de Chatterbox-venv.
3. Training: `sbatch scripts/snellius/finetune_audio.sbatch` (6 epochs, ~1 A100, max 8 uur).
4. Evaluatie: vóór/na op de ongebruikte Nederlandse testset (validation/plan.json) onder vijf condities.

Augmentatie (`dfdetect/augment.py`) wordt op échte én nepspraak toegepast, zodat ruis, galm en codecs geen bewijs voor "nep" worden.
