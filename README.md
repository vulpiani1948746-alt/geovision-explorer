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
python prepare_dataset.py           # crea data/mms_reference e data/mms_test
python baseline_visual.py           # baseline OpenCLIP, salva results/baseline_visual.csv
python extract_frames.py data/videos/video1.mp4 --every 1.0   # estrae un frame al secondo
```

> ⚠️ Lo split di `prepare_dataset.py` alterna le immagini (pari/dispari): va bene solo come
> verifica della pipeline. Immagini consecutive quasi identiche finiscono in entrambi i gruppi
> (data leakage). Per gli esperimenti veri separare per video/sessione.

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
| 1 | Baseline visual-only (OpenCLIP) su MMS-VPR | da eseguire |
| 2 | Dataset ristoranti (10–20 POI, split per sessione) | da fare |
| 3 | Miglioramento baseline visiva | da fare |
| 4 | Baseline OCR-only | da fare |
| 5 | Fusione a pesi fissi | da fare |
| 6 | Adaptive fusion (contributo) | da fare |
| 7+ | Video, multi-POI, demo | estensioni |

## Team

Divisione indicativa: dataset e annotazioni · visual recognition · OCR e fusione · video ed evaluation.
