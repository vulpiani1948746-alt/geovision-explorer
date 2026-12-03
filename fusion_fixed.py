"""Fusione a pesi fissi tra baseline visiva (OpenCLIP) e baseline OCR (Esperimento C).

1. Punteggi visivi: similarità coseno massima con le foto di ogni locale (come baseline_visual.py),
   trasformati in probabilità con softmax(sim / T_vis).
2. Punteggi testuali: punteggi OCR di baseline_ocr.py (letture in results/ocr_cache.json),
   trasformati in probabilità con softmax(score / T_txt). Se l'OCR non legge nessun nome
   i punteggi sono tutti 0 e la distribuzione è uniforme: la fusione segue il visivo.
3. Fusione: P = alpha * P_vis + (1 - alpha) * P_txt; predizione = argmax P.

Il peso alpha NON viene scelto guardando il test: si usa leave-one-video-out, cioè per ogni video
si sceglie alpha migliore sugli altri video e lo si applica a quello escluso.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import open_clip
import torch

from baseline_ocr import load_pois, score
from baseline_visual import SCORINGS, embed, list_images, pick_device, score_places

ALPHAS = np.round(np.arange(0, 1.0001, 0.05), 2)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def video_of(path: str) -> str:
    return Path(path).name.split("_t")[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="data/rome_reference")
    ap.add_argument("--test", default="data/rome_test")
    ap.add_argument("--names", default="annotations/poi_names.csv")
    ap.add_argument("--cache", default="results/ocr_cache.json")
    ap.add_argument("--t-vis", type=float, default=0.01, help="temperatura softmax visiva")
    ap.add_argument("--t-txt", type=float, default=1.0, help="temperatura softmax testuale")
    ap.add_argument("--min-sim", type=float, default=0.8)
    ap.add_argument("--scoring", choices=SCORINGS, default="centered",
                    help="punteggio visivo (vedi baseline_visual.score_places)")
    ap.add_argument("--out", default="results/rome_fusion_fixed.csv")
    args = ap.parse_args()

    # --- visivo
    device = pick_device()
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(device).eval()
    ref, test = list_images(Path(args.reference)), list_images(Path(args.test))
    pois = sorted({lbl for _, lbl in ref})
    vis = score_places(embed([p for p, _ in test], model, preprocess, device),
                       embed([p for p, _ in ref], model, preprocess, device),
                       [lbl for _, lbl in ref], pois, args.scoring).cpu().numpy()

    # --- testo
    names, idf = load_pois(args.names, set(pois))
    cache = json.loads(Path(args.cache).read_text())
    txt = np.array([[score(cache[str(p)], names, idf, args.min_sim)[q] for q in pois]
                    for p, _ in test])

    p_vis, p_txt = softmax(vis / args.t_vis), softmax(txt / args.t_txt)
    y = np.array([pois.index(lbl) for _, lbl in test])
    videos = np.array([video_of(str(p)) for p, _ in test])

    def acc(alpha, mask):
        pred = (alpha * p_vis + (1 - alpha) * p_txt)[mask].argmax(axis=1)
        return (pred == y[mask]).mean()

    # --- leave-one-video-out per scegliere alpha
    pred_loo = np.zeros(len(test), dtype=int)
    chosen = {}
    for v in sorted(set(videos)):
        train = videos != v
        best = max(ALPHAS, key=lambda a: (acc(a, train), -abs(a - 0.5)))
        chosen[v] = best
        m = videos == v
        pred_loo[m] = (best * p_vis[m] + (1 - best) * p_txt[m]).argmax(axis=1)

    every = np.ones(len(test), dtype=bool)
    print(f"Locali: {len(pois)}, immagini di test: {len(test)}, video: {len(set(videos))}")
    print(f"Solo visivo   (alpha=1):   {acc(1.0, every):.3f}")
    print(f"Solo testo    (alpha=0):   {acc(0.0, every):.3f}")
    print(f"Fusione fissa alpha=0.5:   {acc(0.5, every):.3f}")
    print(f"Fusione fissa, alpha scelto leave-one-video-out: {(pred_loo == y).mean():.3f} "
          f"(alpha scelti: {sorted(set(chosen.values()))})")
    print("Curva (solo come analisi, scelta sul test):",
          " ".join(f"{a:.2f}:{acc(a, every):.3f}" for a in ALPHAS[::2]))

    # voto di maggioranza per video con la fusione
    by_video = defaultdict(list)
    for i, v in enumerate(videos):
        by_video[v].append(pred_loo[i])
    ok = sum(np.bincount(p).argmax() == y[videos == v][0] for v, p in by_video.items())
    print(f"Voto di maggioranza per video (fusione): {ok}/{len(by_video)}")

    rows = []
    for i, (path, true) in enumerate(test):
        rows.append({
            "image": str(path), "true": true, "video": videos[i],
            "pred_visual": pois[p_vis[i].argmax()], "pred_text": pois[p_txt[i].argmax()]
            if txt[i].max() > 0 else "nessuna",
            "pred_fusion": pois[pred_loo[i]], "alpha": chosen[videos[i]],
            "correct": int(pred_loo[i] == y[i]),
            "p_vis_top1": round(float(p_vis[i].max()), 4),
            "p_txt_top1": round(float(p_txt[i].max()), 4),
        })
    out = Path(args.out)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Risultati per immagine salvati in {out}")


if __name__ == "__main__":
    main()
