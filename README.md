# GeoVision Explorer

Riconoscimento fine-grained di punti d'interesse (ristoranti, negozi) in immagini e video urbani,
combinando informazioni visive, testuali (OCR) e temporali.

Progetto per il corso *Advanced Machine Learning and Computer Vision*.

- **Topic:** Real-Time Multimodal Point-of-Interest Recognition from Urban Videos
- **Paper di riferimento:** TextInPlace (IROS 2025) — [arXiv](https://arxiv.org/abs/2503.06501) · [codice](https://github.com/HqiTao/TextInPlace)
- **Domanda di ricerca:** l'adaptive fusion di segnali visivi, testuali e temporali migliora il
  riconoscimento fine-grained dei POI in presenza di occlusioni e cambi di prospettiva?

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Utilizzo

```bash
python download_dataset.py          # scarica il campione MMS-VPR in data/mms_vpr
python prepare_dataset.py           # crea data/mms_reference e data/mms_test (split per condizione)
python baseline_visual.py           # baseline OpenCLIP, salva results/baseline_visual.csv
python extract_frames.py data/videos/video1.mp4 --every 1.0   # estrae un frame al secondo
```

`prepare_dataset.py --split condition` (default): reference = giorno/sole e foto social 2019–2021,
test = notte/pioggia e foto social 2022–2025. `--split alternate` (pari/dispari) serve solo come
verifica: immagini quasi identiche finiscono in entrambi i gruppi (data leakage).

Il campione MMS-VPR è sotto licenza CC BY-NC-SA 4.0 e non è incluso nel repository: ognuno lo
scarica con `download_dataset.py`.

## Risultati

### Baseline visual-only su campione MMS-VPR (4 luoghi, OpenCLIP ViT-B-32 laion2b_s34b_b79k)

| Split | Reference | Test | Top-1 | Recall@3 |
|---|---|---|---|---|
| condition (giorno → notte/pioggia) | 23 | 37 | 0.892 (33/37) | 1.000 |
| alternate (pari/dispari) | 30 | 30 | 0.800 (24/30) | 1.000 |

### Baseline visual-only su 25 luoghi vicini di MMS-VPR completo

```bash
python download_mms_subset.py      # scarica Images.tar.gz (2.1 GB), estrae 25 luoghi, cancella l'archivio
python prepare_mms_subset.py       # split per video/data di origine, max 5 immagini per gruppo
python baseline_visual.py --reference data/mms_full_reference --test data/mms_full_test --k 5 --out results/baseline_visual_mms25.csv
```

Luoghi: incroci N-1-\*, N-2-\*, N-3-\* e strade Eh-1-\*, Eh-2-\*, Eh-3-\* (prime tre righe della mappa).
La maggior parte delle immagini sono frame di video (`IMG_0996_frame_155.jpg`): frame vicini sono
quasi identici, quindi lo split raggruppa per video di origine (o per data, per le foto social).

| Split | Reference | Test | Top-1 | Recall@5 |
|---|---|---|---|---|
| per video/data (senza leakage) | 1732 | 805 | **0.481** | 0.793 |
| casuale per immagine (`--random`, con leakage) | 1764 | 773 | 0.580 | 0.865 |

- Lo split casuale gonfia l'accuracy di circa 10 punti: il benchmark ufficiale usa uno split
  casuale 80/20 (CLIP 0.885 su 208 luoghi, con classificatore addestrato), quindi i numeri non
  sono direttamente confrontabili.
- Il margine top1–top2 è un segnale di incertezza utile: mediana 0.033 sulle predizioni corrette,
  0.013 su quelle sbagliate. Rispondendo solo sul 50% delle immagini più sicure l'accuracy sale a
  0.622, sul 25% a 0.761.
- Le immagini sono larghe 256 px: adatte al riconoscimento visivo, non all'OCR delle insegne.
  Per l'OCR servono video propri a risoluzione piena.

Con 4 classi e 30–37 immagini, i numeri del campione servono solo a verificare la pipeline.

### Locali di Roma — uscita 1 (2 dicembre, giorno)

```bash
python prepare_rome.py      # foto -> data/rome_reference, fotogrammi dei video (1 ogni 0,5 s) -> data/rome_test
python baseline_visual.py --reference data/rome_reference --test data/rome_test --k 3 --scoring centered --out results/rome_visual_centered.csv
python baseline_ocr.py      # EasyOCR + confronto con annotations/poi_names.csv
python fusion_fixed.py      # fusione a pesi fissi (visivo "centered"), peso scelto leave-one-video-out
```

Annotazioni: `annotations/rome_day1.csv` (file -> locale) e `annotations/poi_names.csv` (nomi e parole
chiave delle insegne). Database: 15 locali con foto di riferimento (39 foto; bar e gelateria Pezzotti
sono lo stesso locale, P04). Test: 400 fotogrammi da 15 video di 12 locali. Calzedonia (P01) ha solo il
video ed è usato come locale "sconosciuto".

| Metodo | Top-1 | Note |
|---|---|---|
| A. Visual-only (OpenCLIP, max) | 0.820 (328/400) | Recall@3 0.920; voto di maggioranza per video: 15/15 |
| A'. Visual-only (OpenCLIP, centered) | 0.840 (336/400) | Recall@3 0.955; errori verso Il Fagottino da 47 a 19 |
| B. OCR-only (EasyOCR + fuzzy matching) | 0.600 (240/400) | risponde sul 65% dei fotogrammi; quando risponde è giusto al 92,3% |
| C. Fusione fissa (visivo max), alpha leave-one-video-out | 0.887 | |
| C'. Fusione fissa (visivo centered), alpha = 0.5 | 0.868 | |
| C'. Fusione fissa (visivo centered), alpha leave-one-video-out | **0.915** | alpha scelto = 0.1 per tutti i video; 15/15 video con voto di maggioranza |

Fusione: `P = alpha * softmax(sim/0.01) + (1 - alpha) * softmax(score_ocr)`. Quando l'OCR non legge
nessun nome la parte testuale è uniforme e la decisione resta al visivo. Il peso alpha è scelto con
leave-one-video-out (per ogni video, il migliore sugli altri 14), quindi non sul test.

#### Il problema di Il Fagottino (hubness)

Con il punteggio "max", 47 errori visivi su 72 finivano su Il Fagottino (P07). Causa: 3 delle sue 4 foto
di riferimento sono tra le più "generiche" dell'album (inquadrature larghe con alberi, marciapiede e
altri negozi), quindi somigliano a molte facciate e attirano i fotogrammi incerti. È il fenomeno noto
come *hubness* nella ricerca per similarità.

Metodi di punteggio confrontati (`--scoring`; tutti usano solo le foto di riferimento, mai il test):

| Scoring | Roma (15 locali) | MMS-VPR (25 luoghi) | Errori verso P07 |
|---|---|---|---|
| max (baseline) | 0.820 | 0.481 | 47 |
| mean (prototipo per locale) | 0.733 | 0.358 | 69 |
| **centered** (sottrae l'embedding medio dell'album) | **0.840** | 0.475 | 19 |
| csls (sottrae la "genericità" di ogni foto) | 0.715 | 0.481 | 12 |

"centered" è il migliore su Roma e praticamente neutro su MMS-VPR: è il default di `fusion_fixed.py`.
Attenzione: la scelta tra 4 metodi è stata fatta guardando il test di Roma; va confermata sulle riprese
notturne. CSLS elimina quasi del tutto gli errori verso P07 ma ne crea altri verso altri locali.

Osservazioni:
- I due metodi sbagliano in casi diversi: in 32 fotogrammi l'OCR è giusto e il visivo (max) sbagliato.
- La fusione fissa con softmax si adatta già in parte da sola: se l'OCR non legge nulla, conta solo il
  visivo. Il metodo adattivo (Esperimento D) dovrà quindi battere 0.915, non 0.840.
- Errori rimasti con la fusione (34): ora distribuiti su più locali, nessuno domina.
- Errori OCR: insegne con caratteri stilizzati o inclinate non vengono lette (Bonellino P17, Il Cannolo
  Siciliano P18); parole comuni a più locali ("gastronomia") causano confusione.
- "Moca" sull'insegna del bar Pezzotti è il marchio del caffè, non il nome del locale: i loghi dei
  fornitori possono comparire su più locali e ingannare l'OCR.
- Per Calzedonia (sconosciuto) il punteggio visivo è più basso (mediana 0.638 contro 0.733 dei locali
  noti): una soglia può servire a rifiutare i locali sconosciuti.
- Foto e video sono della stessa uscita: risultati ottimistici. La valutazione finale va fatta con
  le riprese notturne o di un altro giorno come test.
Su 4 errori dello split condition, 3 hanno un margine top1–top2 di circa 0.01: un primo indizio
che il margine possa servire come segnale di incertezza per la fusione adattiva.
Dettaglio per immagine in `results/`.

### Zona 2 (università) — test di generalizzazione su una strada nuova

Metodo **congelato dalla zona 1** (nessun parametro scelto sulla zona 2): OpenCLIP "centered" + OCR,
fusione fissa con alpha = 0.10. Database = foto + fotogrammi dei video di giorno (9 dic, 11 locali,
162 immagini); test = fotogrammi dei video di sera (6 dic, 121 immagini di 9 locali) + 11 immagini di
un cartellone pubblicitario (non è un locale). Annotazioni: `annotations/rome_zone2.csv` (segmenti con
t_start/t_end ricontrollati fotogramma per fotogramma, ogni 0,5 s), nomi: `annotations/poi_names_zone2.csv`.

```bash
python prepare_zone2.py     # estrae i fotogrammi dai video 4K (circa 6 minuti)
python evaluate_zone2.py    # risultati in results/zone2_eval.csv
```

| Metodo | Top-1 sera (zona 2) | Prima della revisione dei segmenti |
|---|---|---|
| Solo visivo (centered) | **0.545** | 0.375 |
| Solo OCR | 0.149 (legge un nome nel 19% dei fotogrammi, giusto nel 78% di questi) | 0.120 |
| Fusione fissa alpha = 0.10 | **0.529** | 0.365 |
| Oracolo (visivo o OCR giusto) | 0.579 | 0.417 |
| Voto di maggioranza per segmento | 7/13 | 5/12 |

Caso casuale: 1/11 = 0.09. Per confronto, sulla sera della zona 1 CLIP ottiene 0.726.

Cosa si vede:
- **Le etichette contavano molto**: la prima bozza dei segmenti includeva marciapiede e negozi vicini.
  Restringendo i segmenti ai fotogrammi in cui il locale si vede davvero il visivo passa da 0.375 a
  0.545. Il segmento P21 (Libreria Universitaria) è escluso: nella stessa inquadratura c'è l'insegna
  "Caffè" del bar-tabacchi P22 (ragione sociale On The Road Immobiliare S.r.l.), quindi un locale
  noto e uno sconosciuto insieme.
- **Resta un calo di circa 18 punti rispetto alla zona 1**: video di sera molto più bui (luminosità
  media circa 45 su 255), inquadrature di sbieco camminando, saracinesche chiuse (Bar Pasticceria
  P28: 0/8, Solo Pizza P30: 0/7).
- **Un nuovo "locale calamita"**: molti errori finiscono su Fabula Pâtisserie (P31), come il Fagottino
  nella zona 1. "centered" non basta a eliminarlo del tutto.
- **La fusione non aiuta di sera**: l'OCR legge un nome solo nel 19% dei fotogrammi, quindi decide
  quasi sempre il visivo; con alpha = 0.10 la fusione perde anzi 1-2 punti.
- **Open-set**: la confidenza della fusione separa poco il cartellone dai locali (AUROC 0.64 su sole
  11 immagini sconosciute): serve un segnale migliore della sola confidenza.

Analisi (non risultati, perché guardano il test): con il punteggio "max" il visivo scende a 0.372,
quindi la correzione "centered" della zona 1 aiuta anche qui (+17 punti); alpha tra 0.2 e 0.4
darebbe 0.554, cioè l'alpha della zona 1 è un po' troppo sbilanciato verso il testo per la sera.

## Demo video con riquadri (`demo_live.py`)

```bash
python demo_live.py --video data/rome/night1_2026-12-04_raw/IMG_9130.MOV   # sera: Pane & Vino, Garden Bar
python demo_live.py --video data/rome/day1_2026-12-02_raw/IMG_9041.MOV     # giorno: 3 negozi in panoramica
python demo_live.py --video ... --render-only    # rifà solo la grafica dall'analisi in cache
```

Un fotogramma ogni 0,5 s passa per la pipeline del progetto (CLIP centered su foto + frame di giorno,
OCR, SIFT + RANSAC, fusione alpha = 0,1). Un locale riceve un riquadro solo con una prova
**localizzata**: insegna letta in modo univoco (confidenza OCR ≥ 0,3) oppure ≥ 20 inlier RANSAC che
cadono sulla zona dell'insegna nella foto di riferimento. Tracking: il riquadro compare dopo 2
conferme su 3 campioni, si muove in modo fluido e svanisce quando il locale esce. Le insegne lette
che non sono nel database vengono mostrate come "Non in database". Analisi offline (~1 minuto per
20 s di video sul Mac); se il video è di giorno, i suoi frame vengono tolti dal database.
Output: `results/demo_live_<video>.mp4` (H.264). `demo_video.py` resta la versione precedente.

## Demo avanzata (notebook 03)

`03_geovision_explorer_advanced_demo.ipynb` porta la fusione adattiva del notebook 02 su **video grezzi**:
CLIP + DINOv2 + EasyOCR + SIFT/RANSAC → fusione adattiva → media temporale (N = 5) → rifiuto dei locali
sconosciuti → predizione, confidenza, indizi e video annotato. Nessun ground truth durante l'inferenza;
fusione e soglia open-set addestrate/calibrate solo sul giorno. Dettagli, risultati e stato in
[ADVANCED_DEMO.md](ADVANCED_DEMO.md).

```bash
python3 -m pip install -r requirements_advanced.txt
python3 run_advanced_demo.py --video data/rome/night1_2026-12-04_raw/IMG_9115.MOV
```

Codice: `geovision_engine.py` (motore), `geovision_experiments.py` (addestramento e valutazione),
`geovision_render.py` (video), `run_advanced_demo.py`, `webcam_demo.py`. Uscite in `results/advanced_demo/`
(non versionata: i modelli si ricostruiscono da soli in circa 1 minuto se mancano).

## Analisi degli errori, testo e ORB contro SIFT (notebook 11)

`11_analisi_errori.ipynb` raccoglie le analisi fatte **dopo** il congelamento, solo sulla zona 1. Il sistema congelato
non cambia e Piazza Bologna non viene letta.

**Per leggere i risultati** basta aprire il notebook ed eseguire tutte le celle: usa tabelle e grafici già presenti nel
repository, senza video né modelli. Spunti per relazione e slide: `results/analisi_errori/NOTE_relazione_e_slide.md`.

**Per rifare i calcoli** servono anche i dati e le cache locali (`data/`, `results/open_world/cache/`,
`results/advanced_demo/`), che non sono su GitHub. I comandi, in ordine, sono nella prima cella del notebook.

| Script | Che cosa fa | Tabelle |
|---|---|---|
| `geovision_text_ocr.py`, `geovision_errors_data.py` | letture delle foto e punteggi comuni | cache locali |
| `geovision_errors.py`, `geovision_errors_visual.py` | analisi degli errori e controllo a occhio | `results/analisi_errori/` |
| `geovision_text_analysis.py` | riordino ispirato a TextInPlace | `results/testo_riferimenti/` |
| `geovision_orb.py` | ORB contro SIFT | `results/orb_sift/` |
| `geovision_data_conditions.py` | dati disponibili per il metric learning | `results/fase_E/` |
| `geovision_errors_figures.py` | grafici | `results/analisi_errori/figure/` |

`annotations/controllo_visivo_testo.csv` è un'annotazione preliminare con un solo annotatore: **va ricontrollato a mano** prima di citarlo.
Fotogrammi, esempi e tavole mostrano passanti e targhe: restano sul computer, mai su GitHub (repository pubblico).

## Struttura

```
geovision-explorer/
├── data/                 # non versionata, vedi data/README.md
├── results/              # output degli esperimenti (CSV)
├── download_dataset.py         # campione MMS-VPR (4 luoghi)
├── prepare_dataset.py
├── download_mms_subset.py      # 25 luoghi da MMS-VPR completo
├── prepare_mms_subset.py
├── baseline_visual.py
└── extract_frames.py
```

## Stato

| Fase | Descrizione | Stato |
|---|---|---|
| 1 | Baseline visual-only (OpenCLIP) su MMS-VPR | fatto |
| 2 | Dataset ristoranti (10–20 POI, split per sessione) | uscita 1 fatta, manca la notte |
| 3 | Miglioramento baseline visiva | hubness ridotta con "centered" |
| 4 | Baseline OCR-only | prima versione fatta |
| 5 | Fusione a pesi fissi | fatta (0.915) |
| 6 | Adaptive fusion (contributo) | da fare |
| 7+ | Video, multi-POI, demo | estensioni |

## Team

Divisione indicativa: dataset e annotazioni · visual recognition · OCR e fusione · video ed evaluation.
