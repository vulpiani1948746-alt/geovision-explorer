# GeoVision Explorer – demo avanzata (notebook 03)

## Cosa c'è

| file | cosa fa |
|---|---|
| `03_geovision_explorer_advanced_demo.ipynb` | notebook completo (16 sezioni), eseguito dall'inizio alla fine |
| `geovision_engine.py` | motore: database, cache, CLIP/DINOv2/OCR, SIFT+RANSAC, fusione, open-set, video (`GeoVisionEngine`, `LiveSession`) |
| `geovision_experiments.py` | addestramento fusione (solo giorno), calibrazione open-set (solo giorno), valutazione sera, ablation |
| `geovision_render.py` | video annotato (riusa font/colori/riquadri di `demo_live.py`) |
| `run_advanced_demo.py` | analisi di un video da terminale |
| `webcam_demo.py` | estensione webcam (da testare in locale) |
| `requirements_advanced.txt` | dipendenze aggiuntive |

Uscite (non versionate, `results/` è in `.gitignore`):

```
results/advanced_demo/
├── models/      fusion.joblib, openset.joblib, manifest.json
├── cache/       emb_*.pt, ocr_extra.json, inliers_pairs.json   (solo cache nuove)
├── eval/        openset_calibrazione_giorno.csv, ...
├── frames/      fotogrammi estratti dai video analizzati
└── <video>/     frames.csv, segments.csv, timings.csv, summary.json, <video>_annotato.mp4
```

Le cache del notebook 02 (`data/cache_*.pt|json`, `results/ocr_cache*.json`) vengono **solo lette**.

## Comandi (macOS, terminale di VS Code, dalla root del progetto)

```bash
cd ~/"Desktop/computer vision/geovision-explorer"
python3 -m pip install -r requirements_advanced.txt
```

```bash
python3 run_advanced_demo.py --video data/rome/night1_2026-12-04_raw/IMG_9115.MOV
```

```bash
python3 run_advanced_demo.py --video data/rome/night1_2026-12-04_raw/IMG_9130.MOV --every 1.0 --ocr-every 2
```

```bash
python3 run_advanced_demo.py --rebuild-models
```

```bash
python3 webcam_demo.py --camera 0 --every 1.0 --ocr-every 2
```

Notebook in VS Code: apri `03_geovision_explorer_advanced_demo.ipynb`, scegli il kernel Python 3.13
(quello con torch/open_clip installati) e fai **Run All**. Per rieseguirlo da terminale:

```bash
python3 -m pip install nbconvert
```

```bash
python3 -m jupyter nbconvert --to notebook --execute --inplace 03_geovision_explorer_advanced_demo.ipynb
```

Tempo di esecuzione completo sul Mac (MPS): circa 2,5 minuti con le cache presenti; circa 1 minuto in più
se i modelli in `results/advanced_demo/models/` vanno ricostruiti. La demo con pulsanti (sezione 14) funziona
solo con il kernel attivo (VS Code / Jupyter).

## Protocollo (in breve)

- **Fusione adattiva**: logica del notebook 02, sezione 14. Query = frame dei video di giorno,
  database = sole foto, variante scelta con leave-one-video-out sul giorno.
- **Aggregazione temporale**: media causale delle probabilità sugli ultimi N = 5 fotogrammi
  (N fissato a priori nel notebook 02).
- **Open-set**: 10 segnali, regressione logistica bilanciata, soglia = massimo di Youden J sulle probabilità
  fuori campione (leave-one-POI-out). Noti = frame di giorno con il loro video escluso dal database;
  pseudo-sconosciuti = gli stessi frame con il loro locale tolto da database e vocabolario OCR.
  La sera non è mai usata per addestrare o calibrare.
- **Video nuovo**: stessa estrazione dei dati (1280 px, JPEG q90, `step = round(fps·every)`); embedding,
  OCR e inlier sempre ricalcolati (niente cache); se il video è già nel database, i suoi frame vengono esclusi.

## Risultati misurati (sera, database = foto + frame di giorno)

Tutti i numeri vengono dal notebook 03 eseguito il 7 dicembre 2026.

| | metodo | top-1 (299 immagini) | top-1 (277 fotogrammi) | video giusti (maggioranza) |
|---|---|---|---|---|
| A | solo CLIP | 0,726 | 0,722 | 10/10 |
| B | solo DINOv2 | 0,746 | 0,751 | 8/10 |
| C | solo OCR | 0,334 | 0,314 | 2/10 |
| D | fusione adattiva | 0,856 | 0,848 | 10/10 |
| E | D + temporale (N = 5) | 0,866 | 0,859 | 10/10 |
| F | E + open-set | 0,556 sui noti (accettati e giusti) · sconosciuti rifiutati 100% | accuratezza open-set 0,622 | 6/10 noti · 2/2 sconosciuti |

- **Fusione rispetto al notebook 02.** Il notebook 02 stampa 0,846; la stessa logica sulle cache attuali dà
  0,856. Lo abbiamo verificato con una replica cella per cella: le cache OCR/inlier sono state aggiornate dopo
  l'ultima esecuzione salvata (2181 contro 2179 coppie di sera).
- **Open-set.**
  - Sulla sera: AUROC 0,874 (sul giorno, fuori campione: 0,888).
  - La soglia di giorno (0,743) rifiuta tutti i 48 fotogrammi sconosciuti (P01 18/18, P09 30/30), ma solo il
    55,6% dei noti viene accettato. Fra gli accettati il locale è giusto al 100%.
  - Precision / recall / F1 (classe "sconosciuto"): 0,281 / 1,000 / 0,438.
  - Effetto dello spostamento giorno → sera: ricalibrando la soglia su altri video di sera (leave-one-video-out,
    solo analisi di sensibilità), le soglie vanno da 0,32 a 0,55, i noti accettati salgono al 67,5% e l'F1
    a 0,475.
- **Online = offline.** Su IMG_9115 il motore live (dal .MOV) prende le stesse decisioni della valutazione
  offline nel 100% dei 42 fotogrammi.

## Esempio: `IMG_9115.MOV` (sera, 20,9 s; il nome del locale non viene passato al motore)

- **0–12 s.** Riconosce **P04 Pezzotti (Bar Gelateria)** con confidenza lisciata ≈ 0,95, CLIP e DINOv2 d'accordo,
  nessuna parola chiave letta dall'OCR, pochi inlier (mediana 6). Alcuni fotogrammi dei primi 3 s sono rifiutati
  perché p(noto) oscilla intorno alla soglia.
- **Dopo 15 s.** La camera si sposta, il singolo fotogramma propone Bonellino e poi Il Fagottino, p(noto) crolla
  sotto 0,2 e l'open-set **rifiuta** quelle risposte invece di mostrare un nome sbagliato.
- **Risposta per l'intero video.** "Locale sconosciuto" (47,6% dei fotogrammi accettati, sotto il 50%), con
  candidato più vicino **Pezzotti**. È la conseguenza diretta della soglia severa di sera.
- **Tempi (a freddo).** 42 fotogrammi in 30,6 s: 729 ms per fotogramma, di cui OCR 256 ms e SIFT+RANSAC 383 ms (CLIP 13 ms, DINOv2 24 ms).
- **Tempi dopo il warm-up** (punti SIFT del database precalcolati in 3,6 s), sui primi 10 s:
  - fedele (0,5 s, OCR sempre, RANSAC su tutti i candidati): 584 ms → 1,71 FPS contro 2 richiesti → **non** in tempo reale (0,86×);
  - veloce (0,5 s, OCR ogni 2, RANSAC sui 3 migliori): 340 ms → 2,94 FPS → in tempo reale (1,47×);
  - leggera (1 s, OCR ogni 2, RANSAC sui 3 migliori): 396 ms, 2,52× il tempo reale.
  - Sui primi 10 s le tre configurazioni prendono le stesse decisioni finali.
- **Uscite.** `results/advanced_demo/IMG_9115/` (CSV, JSON, `IMG_9115_annotato.mp4`).

## Stato

| funzionalità | stato |
|---|---|
| pipeline su video grezzo senza ground truth (IMG_9115, IMG_9130, IMG_9041) | verificata |
| online = offline | verificata (100% su IMG_9115) |
| salvataggio/caricamento modelli con manifest e controlli; ricostruzione automatica se mancano | verificata |
| ablation A–F, livello fotogramma e video | verificata |
| open-set calibrato sul giorno, valutato di sera (precision, recall, F1, AUROC, confusione, soglie) | verificato; soglia troppo severa di sera |
| video annotato H.264 con scheda, indizi, linea del tempo e riquadri OCR | verificato |
| localizzazione di più locali tramite riquadri OCR (IMG_9130: P10 e P12) | verificata; può sbagliare con parole generiche ("Dolci" → P07) |
| demo ipywidgets | codice eseguito; **pulsanti da provare in VS Code** |
| tempi e FPS | misurati su questo Mac (MPS); su altri computer cambiano |
| webcam (`webcam_demo.py`) | **da testare in locale** |
| calibrazione open-set per condizione di luce, con un set di sera separato dal test | futuro |
| Streamlit, OCR/RANSAC asincroni, LightGlue | futuro |

## Piano di 2 settimane verso la presentazione

**Settimana 1: dati e solidità dei risultati**
1. **Giorno 1.** Run All del notebook 03 in VS Code, prova dei pulsanti della demo e di `webcam_demo.py`.
   Ripassare insieme alla compagna le sezioni 6, 10 e 11.
2. **Giorni 2–3.** Nuova uscita serale nella stessa via, da usare come **calibrazione di sera** (video diversi dal
   test), più 3–4 negozi *non* nel database come sconosciuti. Estrarre con `prepare_rome_night.py`.
3. **Giorno 4.** Soglia open-set per condizione di luce (giorno/sera), calibrata sui nuovi video; valutazione sul
   test di sera invariato. Ripulire le parole chiave generiche in `poi_names.csv` (es. "dolci").
4. **Giorno 5.** Congelare i risultati: rieseguire il notebook e salvare le tabelle finali, senza toccare più il test.

**Settimana 2: presentazione**
1. **Giorni 6–7.** Slide: problema → TextInPlace → pipeline → fusione adattiva → ablation A–F → open-set (e
   shift giorno/sera) → tempi → limiti.
2. **Giorno 8.** Registrare 2 video annotati per la demo (IMG_9130 multi-locale e un video di giorno),
   più un piano B offline se la demo dal vivo non parte.
3. **Giorno 9.** Prova completa a tempo e domande probabili: leakage, perché Youden, perché N = 5,
   0,846 contro 0,856, "è davvero tempo reale?".
4. **Giorno 10.** Margine per imprevisti.
