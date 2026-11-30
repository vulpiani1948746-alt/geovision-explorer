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

Con 4 classi e 30–37 immagini questi numeri servono solo a verificare la pipeline.
Su 4 errori dello split condition, 3 hanno un margine top1–top2 di circa 0.01: un primo indizio
che il margine possa servire come segnale di incertezza per la fusione adattiva.
Dettaglio per immagine in `results/`.

## Struttura

```
geovision-explorer/
├── data/                 # non versionata, vedi data/README.md
├── results/              # output degli esperimenti (CSV)
├── download_dataset.py
├── prepare_dataset.py
├── baseline_visual.py
└── extract_frames.py
```

## Stato

| Fase | Descrizione | Stato |
|---|---|---|
| 1 | Baseline visual-only (OpenCLIP) su MMS-VPR | fatto |
| 2 | Dataset ristoranti (10–20 POI, split per sessione) | da fare |
| 3 | Miglioramento baseline visiva | da fare |
| 4 | Baseline OCR-only | da fare |
| 5 | Fusione a pesi fissi | da fare |
| 6 | Adaptive fusion (contributo) | da fare |
| 7+ | Video, multi-POI, demo | estensioni |

## Team

Divisione indicativa: dataset e annotazioni · visual recognition · OCR e fusione · video ed evaluation.
