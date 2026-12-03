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
python baseline_visual.py --reference data/rome_reference --test data/rome_test --k 3 --out results/rome_visual.csv
python baseline_ocr.py      # EasyOCR + confronto con annotations/poi_names.csv
```

Annotazioni: `annotations/rome_day1.csv` (file -> locale) e `annotations/poi_names.csv` (nomi e parole
chiave delle insegne). Database: 17 locali con foto di riferimento (40 foto). Test: 400 fotogrammi da
15 video di 12 locali. Calzedonia (P01) ha solo il video ed è usato come locale "sconosciuto".

| Metodo | Top-1 | Note |
|---|---|---|
| Visual-only (OpenCLIP) | **0.820** (328/400) | Recall@3 0.920; voto di maggioranza per video: 15/15 |
| OCR-only (EasyOCR + fuzzy matching) | 0.542 (217/400) | risponde sul 63,5% dei fotogrammi; quando risponde è giusto all'85,4% |
| Oracolo (giusto se almeno uno dei due è giusto) | 0.898 (359/400) | limite superiore per una fusione |

Osservazioni:
- I due metodi sbagliano in casi diversi: in 31 fotogrammi l'OCR è giusto e il visivo sbagliato.
  Una fusione ben fatta può quindi superare entrambi.
- Errori visivi: molti fotogrammi finiscono su Il Fagottino (P07), che ha 4 foto di riferimento.
- Errori OCR: insegne con caratteri stilizzati o inclinate non vengono lette (Bonfellino P17, Il Cannolo
  P18); parole comuni a più locali ("gastronomia") causano confusione (P07, P19 -> P12).
- Per Calzedonia (sconosciuto) il punteggio visivo è più basso (mediana 0.638 contro 0.733 dei locali
  noti): una soglia può servire a rifiutare i locali sconosciuti.
- Foto e video sono della stessa uscita: risultati ottimistici. La valutazione finale va fatta con
  le riprese notturne o di un altro giorno come test.
Su 4 errori dello split condition, 3 hanno un margine top1–top2 di circa 0.01: un primo indizio
che il margine possa servire come segnale di incertezza per la fusione adattiva.
Dettaglio per immagine in `results/`.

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
| 3 | Miglioramento baseline visiva | da fare |
| 4 | Baseline OCR-only | prima versione fatta |
| 5 | Fusione a pesi fissi | da fare |
| 6 | Adaptive fusion (contributo) | da fare |
| 7+ | Video, multi-POI, demo | estensioni |

## Team

Divisione indicativa: dataset e annotazioni · visual recognition · OCR e fusione · video ed evaluation.
