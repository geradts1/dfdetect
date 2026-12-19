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
| `gen_piper_mms.py`, `gen_cb.py` | Nederlandse TTS (Piper, MMS) en stemklonen (Chatterbox Multilingual) maken; `plan.json` = gebruikte FLEURS-bestanden en zinnen | — |
| `nl_test.py`, `nl_launder.py` | DF Arena op Nederlands: origineel, GSM, Opus, ruis+galm, ruis+galm+GSM | `nl_scores.csv` |
| `img_test.py` | B-Free en Community Forensics op 2024–2025-generatoren, origineel en social-media-verwerkt | `img_scores.csv` |
| `aud_test.py` | DF Arena op MLAAD-tiny (EN/DE), origineel, GSM en Opus | `aud_scores.csv` |
