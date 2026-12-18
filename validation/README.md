# Validatie (18-12-2026)

Scripts en resultaten achter de cijfers in de hoofd-README. De mediabestanden zelf zitten niet in de repo.

| Script | Wat | Resultaat |
|---|---|---|
| `enf_whu.py` | ENF-aanwezigheid en spoornauwkeurigheid op ENF-WHU (H0 + H1 met netreferentie) | `enf_whu_50.json` |
| `enf_time.py` | tijdbepaling binnen een 24-uursreferentie | `enf_time.json` |
| `enf_splice.py`, `enf_splice2.py` | knipdetectie via ENF-fase (10,37 s weggeknipt) | `enf_splice.json` |
| `rppg_synth.py` | geïnjecteerde pols in echte gezichtsvideo | `rppg_synth.json` |
| `prep.py` | gelijke hercodering (480p H.264 CRF 23) en gezichtsscreening | — |
| (`dfdetect score`) | 80 video's, alle kanalen | `video_manifest.csv`, `video_scores.csv` |
| `rhythm_test.py` | VAE-Rhythm-fasescan, echt vs. VAE-round-trip | zie README |

Verwachte mappenstructuur naast de repo: `../ext/ENF-WHU-Dataset` (git clone van ghua-ac/ENF-WHU-Dataset),
`../vidtest/matched/` (gehercodeerde video's uit AIGVDBench en Rapidata).
