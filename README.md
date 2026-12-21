# dfdetect: forensische ensemble-deepfakedetector (beeld, video, audio)

Versie 0.3.1, 19 december 2026. Gebouwd voor onderzoeksgebruik in het AI4forensics-lab.

## Wat het doet

Eén commando analyseert een foto, video of audiobestand met acht complementaire kanalen: vijf recent gepubliceerde detectoren met open gewichten (B-Free, Community Forensics, GenD, CaDet, DF Arena), trajectgeometrie (ReStraV) en twee fysische kanalen die onafhankelijk zijn van generatieve modellen: **hartslag (rPPG)** en **netfrequentie (ENF)**. Het resultaat is een reproduceerbaar JSON-rapport met:

- de SHA-256 van het bestand, de tijd van analyse en de software- en platformversies;
- per model de naam, het artikel, de licentie en de SHA-256 of HF-revisie van de gewichten;
- ruwe scores per detector, met een **tijdlijn** voor video (per frame) en audio (per venster van 4 s);
- waarschuwingen, bijvoorbeeld bij geen gezicht, een korte opname of een lage resolutie;
- een **likelihood ratio** met verbaal equivalent, maar **alleen** als er een kalibratiebestand is dat op een casusrelevante referentieset is gefit. Zonder kalibratie geeft de tool bewust géén LR.

```
afbeelding ─┬─ B-Free (volle resolutie) + Community Forensics (384 px) ───────┐
            └─ RetinaFace → uitlijning → GenD (per gezicht) ──────────────────┤
video ──────┬─ 32 frames → B-Free + Community Forensics + GenD per frame ─────┤
            ├─ TEMPOREEL: CaDet (DINOv3, 8 frames) + ReStraV (DINOv2-traject) ─┤
            │             [+ VAE-Rhythm-fasescan, optioneel, GPU]              ├─→ aggregatie
            ├─ HARTSLAG: 20 s dichte frames → POS-rPPG per huidregio ──────────┤   → gestandaardiseerde
            │            (+ experimentele flikker-ENF)                         │     logistische fusie
            └─ audiospoor → DF Arena + ENF ────────────────────────────────────┤   → ln LR (begrensd)
audio ─────── DF Arena (vensters 4 s) + ENF (50 Hz + harmonischen) ───────────┘   → verbale schaal
```

## Modelkeuze (stand december 2026)

| Kanaal | Model | Waarom | Licentie |
|---|---|---|---|
| AI-gegenereerde / ingepainte beelden | **B-Free** (Guillaro et al., CVPR 2025), DINOv2-reg4 ViT-B, 504 px crops zonder resize | Getraind op semantisch gelijke echt/nep-paren, waardoor het model minder content- en formaatbias leert. Robuust tegen social-media-hercompressie, en de score blijft stabiel als een beeld langer online circuleert. Werkt op het hele beeld, niet alleen op gezichten. | GRIP-UNINA, **alleen non-profit**. Controleer dit voor operationeel NFI-gebruik. |
| AI-gegenereerde beelden, breed | **Community Forensics** (Park & Owens, CVPR 2025), ViT-S/16 384 px | Getraind op beelden van ~4.800 generatoren. In onze test (zie hieronder) veel robuuster dan B-Free op 2025-generatoren (FLUX, Imagen 4, Seedream 3, Nano Banana). | MIT |
| Gezichtsmanipulatie (swap, reenactment, lipsync) | **GenD** CLIP ViT-L/14 (Yermakov et al., WACV 2026) | Alleen de LayerNorms worden getraind (0,03%), met features op een hypersfeer en metric learning. In het artikel de beste gemiddelde cross-dataset-AUROC over 14 video-benchmarks (2019–2025). De uitlijning volgt exact de pijplijn van de auteurs. | MIT |
| **Temporeel**: volledig AI-gegenereerde video (Sora, Veo, Kling, Wan, …) | **CaDet** (Sun, Li, Mei, Shou, arXiv 2611.21114, nov 2026): bevroren DINOv3 ViT-L/16 met een artefactpad (getraind op echt vs. VAE-reconstructie) en een semantisch pad | Benut “VAE Rhythm”: de temporele VAE van een videogenerator decodeert frames in groepen, wat een periodiek spoor achterlaat. Beste AUROC van de 2026-vergelijkingen op AIGVDBench, DF26 en drie closed-source generatoren uit 2026. Score = z-som t.o.v. echte video (0 = typisch echt). Draait op CPU (~8 s per video). De zero-shot fasescan zelf (`--rhythm`) vraagt een GPU. | MIT (code); DINOv3-licentie (Meta) voor de backbone |
| Temporeel, aanvullend | **ReStraV** (Internò et al., NeurIPS 2025) | Natuurlijke video volgt rechtere paden in DINOv2-ruimte. Er zijn geen getrainde gewichten vrijgegeven; de geometrie-features gaan de fusie in en krijgen hun gewicht bij jouw kalibratie. | methode; DINOv2 Apache-2.0 |
| **Hartslag (rPPG)** | POS (Wang et al. 2017) per huidregio (voorhoofd, wangen, heel gezicht) + achtergrond | Een echt gezicht vertoont een ruimtelijk coherente pols; swaps en gegenereerde gezichten vaak niet. Features: puls-SNR, coherentie en HR-verschil tussen regio's, HR-stabiliteit, contrast gezicht–achtergrond. Trainingsvrij en uitlegbaar (pulsspoor in het rapport). | eigen implementatie |
| **ENF** (netfrequentie) | STFT-spoor rond 50 Hz + harmonischen (SNR-gewogen), fase-discontinuïteit, matching tegen netreferentie | TTS/VC/AI-audio mist doorgaans ENF. Met een referentie (TenneT/ENTSO-E of eigen netrecorder) kan het opnametijdstip gecontroleerd worden. | eigen implementatie |
| Spraak (TTS, VC, codec, zang) | **DF Arena 500M** (RAPTOR, Kulkarni et al. 2026): XLS-R 300M, attentie over alle lagen, Conformer | Op de Speech Anti-Spoofing Arena gemiddeld 5,09% EER over 24 datasets. ASVspoof 5 is het zwaarst (13,4%). De originele wrapper bekijkt alleen de eerste 4 s; hier wordt de **hele** opname in vensters gescoord. | zie HF-modelkaart (“other”) |

## Wat ik hier heb geverifieerd (CPU, 18-12-2026)

### Basisdetectoren
- **B-Free** reproduceert de referentielogits van de auteurs op hun demobeelden tot op 4 decimalen.
- **GenD** op FaceForensics++-frames: echt −2,4 tot +0,7, alle vier manipulaties (DF, F2F, FS, NT) +3,2 tot +4,9. Op 4 Celeb-DF-frames scoorden echte frames hoger dan nep-frames: een te kleine steekproef om iets over te zeggen, maar wel een teken dat de ruwe logit per bron anders ligt. **Kalibratie op casusmateriaal is verplicht.**
- **DF Arena**: 20 LibriSpeech-opnames rond −11, tegenover 20 VITS-TTS-opnames tot +11.

### Video: 80 clips, 12 generatoren, gelijk gehercodeerd
Testset: 40 echte clips (AIGVDBench-real, CC-BY-4.0) en 40 AI-video's van Sora, Veo 2/3, Kling, Pika, Ray2, Runway-alpha, Hunyuan, Wan 2.1, Jimeng, Luma en Vidu (AIGVDBench, CC-BY-4.0; Rapidata, Apache-2.0). **Alles is identiek gehercodeerd naar 480p H.264 CRF 23**, omdat de echte clips oorspronkelijk 1080p waren en de nepclips ≤720p: zonder hercodering kan een detector op resolutie scheiden.

| Kanaal | AUC (los) | Fusie, 5-voudige kruisvalidatie ×10 | AUC | EER | Cllr | minCllr |
|---|---|---|---|---|---|---|
| B-Free (frames) | 0,86 | B-Free | 0,84 | 0,21 | 0,72 | 0,60 |
| **CaDet (temporeel)** | **0,89** | CaDet | 0,88 | 0,20 | 0,71 | 0,53 |
| ReStraV | 0,75 (θ-variantie) | ReStraV | 0,71 | 0,35 | 0,88 | 0,77 |
| GenD (gezichten, n=46) | 0,71 | **B-Free + CaDet** | **0,91** | **0,18** | **0,56** | **0,44** |
| rPPG (n=12) | 0,63–0,81 | B-Free + GenD + CaDet (n=46) | 0,89 | 0,18 | 0,60 | 0,46 |

- Bij een vals-positiefpercentage van 5% vangt CaDet alle Hunyuan-, Pika-, Ray2-, Veo 2- en Kling-clips en 2/3 van Runway-alpha. Zwakker: Sora (60%), Veo 3, Wan en Vidu (50%), Jimeng en Luma (0%). Per generator gaat het om 1–5 clips, dus dit is een indicatie.
- **ReStraV** voegt bij deze kleine set nog niets toe aan de fusie. Er zijn geen getrainde gewichten vrijgegeven; met een paar honderd eigen referentievideo's kan dat veranderen.
- **VAE-Rhythm-fasescan** (`--rhythm`): getest op een echte clip tegenover dezelfde clip na één Wan2.1-VAE-round-trip (192 px). Het ritme verschijnt zoals verwacht (C4 0,38 → 0,74; Ppk 0,36 → 0,48). Op CPU kost één scan ~11 min, dus dit is alleen praktisch op een GPU (1–3 min per 720p-clip volgens de auteurs).
- **Voorbehoud**: CaDet is getraind met echte clips uit AIGVDBench, dus de echte testclips kunnen in de trainingsdata gezeten hebben. Dat zou de cijfers flatteren. Een onafhankelijke test op eigen NFI-materiaal is nodig.

### Onbekende generatoren (video, leave-one-generator-out)
Fusie B-Free + CaDet gekalibreerd zonder de geteste generator, en met 20% van de echte clips buiten de kalibratie: **AUC 0,905, Cllr 0,56**, net zo goed als bij gewone kruisvalidatie. De kalibratie generaliseert dus naar nieuwe generatoren. Sora, Veo 3 en Wan krijgen bij ongeveer de helft van de clips een LR > 1; 18% van de echte clips krijgt ook een LR > 1.

### Beelden: 2024–2025-generatoren, origineel en na social-media-verwerking
175 beelden: 35 echte (RAISE-camerafoto's en LAION) en 140 AI-beelden (DALL·E 3, Midjourney 6.1, FLUX-dev, Imagen 3 uit Community Forensics-Eval; Imagen 4, Seedream 3 en Nano Banana uit Rapidata/bitmind). Variant "social" = langste zijde ≤1280 px + JPEG q75.

| AUC per generator | B-Free | Community Forensics | Fusie (kruisval.) | B-Free social | CommFor social |
|---|---|---|---|---|---|
| DALL·E 3 | 1,00 | 1,00 | 1,00 | 1,00 | 1,00 |
| Imagen 3 | 0,92 | 0,99 | 1,00 | 0,78 | 0,96 |
| Midjourney 6.1 | 0,82 | 0,90 | 0,93 | 0,81 | 0,88 |
| FLUX-dev | 0,51 | 0,98 | 0,97 | 0,56 | 0,96 |
| **Imagen 4** (2025) | 0,43 | **0,98** | 0,96 | 0,61 | 1,00 |
| **Seedream 3** (2025) | 0,34 | **0,97** | 0,97 | 0,46 | 0,89 |
| **Nano Banana** (2025) | 0,74 | **0,94** | 0,95 | 0,73 | 0,93 |
| **Totaal** | 0,68 | **0,97** | 0,97 (Cllr 0,36) | 0,71 | 0,94 |

**B-Free alleen is op de nieuwste generatoren onvoldoende** (op toevalsniveau voor FLUX, Imagen 4 en Seedream 3). Daarom is Community Forensics vanaf versie 0.3.0 een vast kanaal. Voorbehoud: de echte beelden en vier generatoren komen uit de evaluatieset van Community Forensics zelf (niet uit de training); Imagen 4, Seedream 3 en Nano Banana zijn onafhankelijk.

### Spraak: MLAAD-tiny, Engels en Duits, met telefoon- en Opus-kanaal
211 clips: 69 TTS-systemen (Engels en Duits, waaronder TTS van dezelfde spreker als de echte Duitse opnames) tegenover 90 echte M-AILABS-opnames. Kanalen: origineel, GSM-telefonie (300–3400 Hz, 8 kHz) en Opus 16 kbit/s (spraakbericht).
- AUC 0,998 (origineel), 0,991 (GSM), 0,997 (Opus); geen enkel TTS-systeem volledig gemist.
- **Maar: MLAAD zit in de trainingsdata van DF Arena** (modelkaart). Deze cijfers zijn dus te optimistisch en gelden niet als onafhankelijke validatie.
- Wel bruikbaar: GSM en Opus verschuiven echte spraak richting "nep" (mediaan van −9 naar −4 à −6). Met de ruwe nulgrens stijgt het aandeel valse alarmen van 2% naar 9–11%. **Kalibreer per kanaal** (bijv. aparte referentieset met telefoonopnames).

### Spraak: onafhankelijke Nederlandse test, met "wasstraat"
40 echte Nederlandse opnames (Google FLEURS, CC-BY-4.0) tegenover 50 zelf gegenereerde: **Piper** (vier Nederlandse/Vlaamse stemmen, *niet* in MLAAD), **MMS-TTS Nederlands** (wel in MLAAD, als controle) en **Chatterbox Multilingual stemklonen** van FLEURS-sprekers. Whisper bevestigde dat de klonen verstaanbaar Nederlands zijn. XTTS v2 is overgeslagen: die vraagt akkoord met de CPML-licentie.

| Conditie (op echt én nep) | AUC alle | Piper | MMS | Chatterbox-klonen | Echte opnames met ruwe score > 0 |
|---|---|---|---|---|---|
| Origineel | **1,00** | 1,00 | 1,00 | 1,00 | 0% |
| GSM-telefonie | 0,99 | 1,00 | 1,00 | 0,97 | 0% |
| Opus 16 kbit/s | 1,00 | 1,00 | 1,00 | 1,00 | 0% |
| Ruis (SNR 15 dB) + galm (RT60 0,3 s) | **0,80** | 0,88 | 0,96 | **0,52** | 30% |
| Ruis + galm + GSM | **0,60** | 0,71 | 0,70 | **0,34** | **100%** |

**Belangrijkste waarschuwing van de hele validatie:** op schone opnames is de audiodetector uitstekend, maar met een eenvoudige "wasstraat" (ruis, galm, telefoon) is hij te misleiden. Bovendien krijgen *echte* opnames onder die condities een "nep"-score. Daarom (vanaf 0.3.1):
- meet de tool per opname de **bandbreedte** (energie 4,2–7,5 kHz) en een **SNR-schatting**, en zet bij telefoonband of SNR < 28 dB een expliciete waarschuwing in het rapport. Getest op een niet voor de drempels gebruikte helft: 100% van de gedegradeerde opnames gemarkeerd, 9% van de originele (de ruizige);
- moet een LR onder zulke condities uit een kalibratie komen met opnames onder **dezelfde** condities;
- is DF Arena bijgetraind met ruis-, galm- en codec-augmentatie: zie [het resultaat](#resultaat-eerste-run-colab-a100-20-12-2026). Op de roadmap staat nog een tweede, robuuster audiomodel.

### Hartslag (rPPG)
- Algoritmetest met een **geïnjecteerde pols** van bekende frequentie in echte gezichtsvideo (gezicht ≥150 px): bij 2 grijswaarden amplitude **5/5 binnen 1,5 bpm**, bij 1 grijswaarde maar 1/10. Een echte pols is ongeveer 0,5–1 grijswaarde. **Op sterk gecomprimeerd YouTube-materiaal is rPPG dus niet bruikbaar**; wel op redelijke kwaliteit (eigen camera, lage compressie, gezicht ≥100 px, ≥10 s).
- De tool weigert rPPG bij gezichten kleiner dan 100 px (status in het rapport) en meet HR-stabiliteit alleen bij ≥10 s beeld.

### ENF (netfrequentie), op echte opnames: ENF-WHU
130 echte opnames met netreferentie + 40 zonder ENF (Hua et al., IEEE TIFS 2021); getest op 65 + 40.
- **Aanwezigheid**: puls-SNR AUC **0,984** (EER 8%); spreiding van het spoor AUC 0,96.
- **Spoornauwkeurigheid** t.o.v. netreferentie: mediane correlatie 0,83, mediane fout 12 mHz.
- **Tijdbepaling** binnen een netreferentie van 24 uur: **6/9 binnen 3 s**. Alle matches met ρ ≥ 0,6 klopten, alle missers hadden ρ ≤ 0,34. Het rapport geeft die betrouwbaarheid mee.
- **Splice-detectie** via ENF-fase (10,37 s weggeknipt): AUC 0,62, gelokaliseerd in 9/24. **Alleen indicatief**; werkt bij zeer sterke ENF (SNR >35 dB).
- Automatische 50/60 Hz-keuze faalde bij 9/65 ruizige opnames. **Standaard staat daarom 50 Hz vast** (`--mains 60` of `auto` voor buitenlands materiaal).
- Experimenteel: **video-ENF** via aliasing van lichtflikkering (alleen per frame-gemiddelde; bij 25 fps onder 50 Hz is de alias 0 Hz en dus onbruikbaar). Rolling-shutter-ENF staat op de roadmap.

### Regressietests
`pytest tests/`: 8 tests. Referentiepariteit B-Free, richting GenD, metrieken, ENF-spoor (<10 mHz), ENF-afwezigheid, splice in synthetisch signaal (z 43–198 vs ~4,5), referentiematch, en POS-hartslag (±3 bpm).

## Installatie

```bash
git clone https://github.com/geradts1/dfdetect.git && cd dfdetect
pip install -e .                 # Python ≥3.10; GPU wordt automatisch gebruikt
bash scripts/download_weights.sh # ~5 GB, met MD5/SHA-256-controle
pytest -q tests/                 # regressietests (zet DFDETECT_EXT naar de clone van GenD en B-Free voor de demodata)
```

## Gebruik

```bash
# 1. Losse analyse (zonder kalibratie: alleen ruwe scores)
dfdetect analyze verdacht.mp4 --case-id 2026-123 --out rapport.json

# 2. Referentieset scoren (csv met path,label[,group]; label 0/real/bonafide of 1/fake/spoof)
dfdetect score referentie.csv --out scores.csv

# 3. Kalibratie en fusie fitten (per modaliteit en per beschikbare featurecombinatie)
dfdetect calibrate scores.csv --out kalibratie_2026Q4.json

# 4. Valideren op een APARTE testset: AUC, EER, TPR@FPR 1/5%, Cllr, minCllr, Cllr_cal
dfdetect score testset.csv --out test_scores.csv
dfdetect evaluate test_scores.csv --calibration kalibratie_2026Q4.json

# 5. Casus met LR
dfdetect analyze verdacht.mp4 --calibration kalibratie_2026Q4.json --out rapport.json

# ENF los: spoor + tijdbepaling tegen netreferentie (csv met Hz per seconde, of een netopname .wav)
dfdetect enf opname.wav --reference tennet_2026-03-01.csv --reference-start 2026-03-01T00:00:00+01:00
# Kanalen aan/uit (standaard: alles behalve de dure VAE-Rhythm-scan)
dfdetect analyze clip.mp4 --rhythm          # + zero-shot VAE Rhythm (GPU)
dfdetect analyze clip.mp4 --no-rppg --mains 60 --enf-reference ref.csv

# Bijtrainen op de nieuwste generatoren (GPU aanbevolen)
python -m dfdetect.finetune face  train.csv --val val.csv --out runs/gend_2026q4
python -m dfdetect.finetune audio train.csv --val val.csv --out runs/dfarena_2026q4
dfdetect --face-model runs/gend_2026q4 --audio-weights runs/dfarena_2026q4/pytorch_model.bin analyze ...
```

De hypothesen in het rapport zijn standaard *Hp: (deels) AI-gegenereerd of gemanipuleerd* en *Hd: authentieke opname*. Pas ze per casus aan in `analyze.py`. Een kalibratie geldt alleen voor de condities van de referentieset (bron, compressie, platform, taal).

## De nieuwste data om op bij te trainen en te valideren

| Set | Inhoud | Gebruik |
|---|---|---|
| **AIGI-26** (arXiv 2611.30236, nov 2026) | 253.200 beelden van 26 generatoren uit 2025–2026 | beeld: valideren en bijtrainen |
| **DailyBench** (arXiv 2607.24016) | moderne T2I-synthese én objectmanipulatie | beeld: lokale edits |
| **RealHD** (arXiv 2602.10546) | T2I met >10k prompts, inpainting met maskers, refinement, faceswap | beeld: training |
| B-Free *viral images* + *new generators* (jan 2026) | in-the-wild verspreide beelden | beeld: robuustheid na delen |
| **Deepfake-Eval-2024** | 45 u video, 56,5 u audio, 1.975 beelden uit de praktijk, 52 talen | alle drie: in-the-wild-validatie. Open-source detectoren verliezen hier 45–50% AUC. |
| **FVBench** (CVPR 2026) | 30 videogeneratoren (o.a. Wan2.1, Hailuo, Kling) | volledig AI-gegenereerde video |
| **DF26**, **CCDF** (bewakingsbeelden), **AV-FABLE** (998 u lange video met korte audio- en beeldedits) | 2026 | video, lokalisatie, CCTV-scenario |
| **ASVspoof 5**, **ML-ITW** (meertalig in-the-wild), **AffectDF** (emotionele TTS) | spraak | audio |

Controleer licentie en beschikbaarheid per set. Voor rapportage zijn **eigen NFI-referentieopnames** (zelfde camera's, platforms en compressie als in de casus) belangrijker dan elke publieke benchmark.

## Grenzen (lees dit voor gebruik)

1. Ruwe scores zijn **niet** vergelijkbaar tussen detectoren of bronnen. Gebruik alleen de gekalibreerde LR. De fusie standaardiseert de features en kiest bij ontbrekende kanalen (geen gezicht, geen audio, te kort voor ENF) automatisch de grootste passende gekalibreerde combinatie.
2. **Afwezigheid van een hartslag of van ENF is zwak bewijs**: compressie, slecht licht, beweging, kleine gezichten, batterijapparaten en ruisonderdrukking in telefoons wissen deze signalen ook. De LR-kalibratie moet dat meenemen.
3. CaDet is sterk op de huidige generatoren, maar zwakker op Jimeng, Luma, Veo 3 en Wan. Generatoren die geen temporele VAE gebruiken, ontlopen het VAE-Rhythm-principe.
4. Adversariële aanvallen zijn niet getest.
5. Licenties: B-Free is **alleen non-profit**; CaDet gebruikt DINOv3 (Meta-licentie). Beide juridisch laten toetsen voor operationeel gebruik.
6. Snelheid op CPU: ~1–2 min per video met alle kanalen. Op een GPU is dat een veelvoud sneller.

## Roadmap

- **Video-AIGC**: CaDet-GF (traint zonder gegenereerde video) en VAE-Rhythm-plug-in als z-score bij de fusie; zero-shot scan standaard aan op GPU.
- **rPPG**: een geleerd rPPG-model (bijv. uit rPPG-Toolbox) naast POS, en validatie op UBFC-rPPG/PURE (aanvragen via de eigenaren) en eigen NFI-opnames met referentie-ECG. Koppeling met jullie bloedstroomonderzoek.
- **ENF**: rolling-shutter-video-ENF, harmonische versterking volgens Hua et al. (2021) voor ruizige opnames, en een koppeling met een TenneT/ENTSO-E-frequentiearchief.
- **Beeld**: MAFDNet (AIGI-26), RED, PPM-CLIP, HEDGE. **Gezicht**: GenD-PE/DINO als extra ensembleleden, FSFM, Veritas. **Audio**: DF Arena 1B, XLSR-SLS, GraphSeal.

## Mappen

```
dfdetect/         analyse, CLI, kalibratie (LR), metrieken (Cllr/minCllr), fine-tuning
dfdetect/backends temporal.py (CaDet, VAE Rhythm, ReStraV), rppg.py (POS), enf.py (ENF + referentiematch)
third_party/      gevendorde code van GenD (MIT) en B-Free (GRIP, non-profit). Het DF Arena-netwerk wordt
                  tijdens gebruik uit de officiële Hugging Face-download geladen (licentie "other").
scripts/          download_weights.sh
tests/            regressietests (B-Free-pariteit, GenD-richting, metrieken, ENF, rPPG)
validation/       scripts + resultaten van de validaties hierboven (ENF-WHU, rPPG-injectie, 80 video's)
examples/         voorbeeldrapport (testvideo FF++ DF-frames + TTS-audio)
```

## Licentie en bronvermelding

De eigen code staat onder de MIT-licentie (zie `LICENSE`). Meegeleverde code van derden houdt haar eigen licentie: GenD (MIT) en **B-Free (GRIP-UNINA: alleen voor informatieve en non-profitdoeleinden)**. Modelgewichten worden apart gedownload en vallen onder hun eigen voorwaarden (B-Free: GRIP; GenD: MIT; CaDet/VAE Rhythm: MIT met DINOv3-licentie van Meta; DF Arena: zie de modelkaart op Hugging Face).

Gebruik je resultaten van deze tool in een publicatie, vermeld dan ook de oorspronkelijke artikelen: Guillaro et al. (CVPR 2025, B-Free), Yermakov et al. (WACV 2026, GenD), Sun et al. (arXiv 2611.21114, VAE Rhythm/CaDet), Internò et al. (NeurIPS 2025, ReStraV), Kulkarni et al. (arXiv 2603.06164, DF Arena), Wang et al. (IEEE TBME 2017, POS) en Hua et al. (IEEE TIFS 2021, ENF-WHU).

Validatiedata: AIGVDBench (CC-BY-4.0), Rapidata text-2-video (Apache-2.0) en ENF-WHU (Hua et al.). De video's en opnames zelf zitten niet in deze repository; `validation/` bevat alleen scripts, bestandsnamen en scores.

## Robuuste audio-fine-tune op Colab of Snellius

`notebooks/dfdetect_robust_audio_colab.ipynb` (Colab, A100/L4) en `scripts/snellius/` (Slurm) trainen DF Arena bij met ruis-, galm- en codec-augmentatie (`dfdetect/augment.py`) op echte én nepspraak. Ze meten de AUC vóór en na op de Nederlandse testset (`validation/build_nl_testset.py`, `validation/nl_eval.py`), onder vijf condities. Piper-sprekers en zinnen uit de testset zitten niet in de trainingsdata.

### Resultaat eerste run (Colab A100, 20-12-2026)

Training: alleen Nederlands, 2.761 echte FLEURS-opnames (train/dev) tegen 1.140 nepclips (540 Chatterbox-klonen van andere FLEURS-sprekers, 360 MMS, 240 Piper met drie stemmen die níet in de test zitten). MLAAD is weggelaten, omdat de echte M-AILABS-opnames door rate limits niet waren gedownload: alleen anderstalige nep zou "niet-Nederlands = nep" kunnen leren. Verder: 6 epochs, lr 1e-5, conformer-backend + LayerNorms (28% van de parameters), augmentatie bij 80% van de clips. Bewaard is het checkpoint met de laagste gemiddelde EER op een aparte validatieset (schoon en ruis + galm + GSM). Die EER bij ruis + galm + GSM daalde van 0,446 naar 0,149 (AUC 0,59 → 0,92).

Testset: dezelfde 40 echte en 50 nepopnames als hierboven, opnieuw opgebouwd (de Chatterbox-klonen opnieuw gegenereerd). "Echt als nep" en "nep herkend" gelden bij de vaste drempel score > 0.

| Conditie | AUC vóór | AUC na | EER vóór | EER na | Echt als nep vóór | na | Nep herkend vóór | na |
|---|---|---|---|---|---|---|---|---|
| Origineel | 1,000 | 1,000 | 0,000 | 0,000 | 0% | 0% | 100% | 100% |
| GSM | 0,998 | 1,000 | 0,013 | 0,000 | 35% | 0% | 100% | 96% |
| Opus | 0,995 | 1,000 | 0,045 | 0,000 | 25% | 0% | 100% | 100% |
| Ruis + galm | 0,845 | 0,899 | 0,235 | 0,140 | 35% | 3% | 84% | 64% |
| Ruis + galm + GSM | 0,732 | 0,871 | 0,265 | 0,210 | **100%** | **0%** | 100% | 54% |

AUC per nepsysteem bij ruis + galm + GSM (vóór → na; 5 clips per Piper-stem, 15 Chatterbox, 15 MMS): Chatterbox 0,47 → 0,76, MMS 0,84 → 1,00, Piper mls 0,77 → 1,00, nathalie 0,87 → 0,97, pim 0,97 → 1,00, maar **rdh 0,79 → 0,44**.

Wat dit zegt:
- Bij telefoon- en internetcodecs is het probleem opgelost: geen echte opnames meer als nep, en de scheiding blijft perfect.
- Bij ruis en galm scheidt het model beter, en de vaste drempel is nu voorzichtig: bijna geen echte opnames meer als nep, maar 36–46% van de nep wordt dan gemist. Gebruik daarom een LR uit een kalibratie onder dezelfde condities (`calibrate`), niet de ruwe drempel.
- Niet elke generator verbetert: Piper-rdh werd slechter. De testset is klein (40/50), dus de verschillen per systeem zijn onzeker.
### Herhaling (Colab L4, 21-12-2026)

Een tweede, onafhankelijke run, met dezelfde code en nieuwe Chatterbox-klonen. Training: 2.761 echte opnames tegen 960 nepclips (360 Chatterbox, 360 MMS, 240 Piper), 5 epochs met batch 16. MLAAD is weer automatisch overgeslagen, omdat de echte opnames door rate limits ontbraken. Op de validatieset daalde de EER bij ruis + galm + GSM van 0,411 naar 0,159 (AUC 0,61 → 0,93). De gewichten staan in Google Drive.

| Conditie | AUC vóór → na | EER vóór → na | Echt als nep vóór → na | Nep herkend vóór → na | (run 1: AUC na) |
|---|---|---|---|---|---|
| Origineel | 1,000 → 1,000 | 0,000 → 0,000 | 0% → 0% | 98% → 98% | 1,000 |
| GSM | 0,998 → 1,000 | 0,045 → 0,000 | 35% → 0% | 100% → 94% | 1,000 |
| Opus | 0,988 → 1,000 | 0,045 → 0,000 | 30% → 0% | 100% → 98% | 1,000 |
| Ruis + galm | 0,799 → 0,853 | 0,208 → 0,223 | 42% → 0% | 80% → 56% | 0,899 |
| Ruis + galm + GSM | 0,604 → 0,879 | 0,455 → 0,200 | 100% → 0% | 100% → 30% | 0,871 |

AUC per nepsysteem bij ruis + galm + GSM (vóór → na): Chatterbox 0,29 → 0,75, MMS 0,82 → 0,98, Piper mls 0,78 → 0,99, nathalie 0,53 → 0,95, pim 0,81 → 1,00, rdh 0,58 → 0,67.

Beide runs laten hetzelfde zien. Bij codecs is het probleem opgelost. Bij ruis + galm + GSM stijgt de AUC naar ongeveer 0,87–0,88, en er worden geen echte opnames meer als nep aangewezen. Maar bij de vaste drempel wordt dan het grootste deel van de nep gemist. Een gekalibreerde LR onder dezelfde condities is daarom nodig. Stemklonen (Chatterbox) en Piper-rdh blijven het moeilijkst.

- Nog te doen: MLAAD mét zijn echte opnames, echte ruis en kamerakoestiek (MUSAN, RIR's), meer en andere stemkloners (o.a. F5/XTTS-achtig), en een grotere, onafhankelijke Nederlandse testset.

