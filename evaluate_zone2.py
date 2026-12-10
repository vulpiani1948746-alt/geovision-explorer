"""Test di generalizzazione sulla zona 2: metodo deciso sulla zona 1, applicato SENZA modifiche.

Parametri congelati dalla zona 1 (non si guardano i risultati della zona 2 per sceglierli):
  - visivo: OpenCLIP ViT-B-32, punteggio "centered" (scelto contro l'hubness del Fagottino)
  - testo:  EasyOCR en+it, rapidfuzz con soglia 0.8, pesi idf
  - fusione fissa: P = alpha*softmax(vis/0.01) + (1-alpha)*softmax(ocr/1.0), alpha = 0.10
Protocollo: database = foto + fotogrammi di GIORNO (9 dic), test = fotogrammi di SERA (6 dic).
Le righe "analisi" (curva di alpha, altri punteggi) sono solo diagnostica, non risultati.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import open_clip

from baseline_ocr import load_pois, score
from baseline_visual import SCORINGS, embed, list_images, pick_device, score_places

ALPHA_ZONE1, T_VIS, T_TXT, MIN_SIM, SCORING = 0.10, 0.01, 1.0, 0.8, "centered"


def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def ocr_lists(paths, cache_path: Path):
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [p for p in paths if str(p) not in cache]
    if todo:
        import easyocr
        reader = easyocr.Reader(["en", "it"], gpu=True, verbose=False)
        for i, p in enumerate(todo, 1):
            cache[str(p)] = [(t, float(c)) for _, t, c in reader.readtext(str(p))]
            if i % 25 == 0 or i == len(todo):
                print(f"OCR {i}/{len(todo)}")
                cache_path.write_text(json.dumps(cache, ensure_ascii=False))
    return [cache[str(p)] for p in paths]


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="data/zone2_reference")
    ap.add_argument("--test", default="data/zone2_test")
    ap.add_argument("--unknown", default="data/zone2_unknown")
    ap.add_argument("--names", default="annotations/poi_names_zone2.csv")
    ap.add_argument("--cache", default="results/ocr_cache_zone2.json")
    ap.add_argument("--out", default="results/zone2_eval.csv")
    args = ap.parse_args()

    ref = list_images(Path(args.reference))
    test = list_images(Path(args.test))
    unk = list_images(Path(args.unknown))
    pois = sorted({l for _, l in ref})
    device = pick_device()
    model, _, prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    model = model.to(device).eval()
    R = embed([p for p, _ in ref], model, prep, device)
    Q = embed([p for p, _ in test + unk], model, prep, device)
    vis = {m: score_places(Q, R, [l for _, l in ref], pois, m).cpu().numpy() for m in SCORINGS}

    kw, idf = load_pois(args.names, set(pois))
    ocr = ocr_lists([p for p, _ in test + unk], Path(args.cache))
    txt = np.array([[score(o, kw, idf, MIN_SIM)[q] for q in pois] for o in ocr])

    n = len(test)
    y = np.array([pois.index(l) for _, l in test])
    pv, pt = softmax(vis[SCORING] / T_VIS), softmax(txt / T_TXT)
    fused = lambda a: a * pv + (1 - a) * pt
    acc = lambda P: float((P[:n].argmax(1) == y).mean())
    read = txt[:n].max(1) > 0
    ocr_ok = (txt[:n].argmax(1) == y) & read

    print(f"Database: {len(pois)} locali, {len(ref)} immagini (giorno) | test sera: {n} | sconosciuti: {len(unk)}")
    print(f"Solo visivo (centered):        {acc(pv):.3f}")
    print(f"Solo OCR:                      {ocr_ok.mean():.3f}  (legge un nome nel {read.mean():.0%}, "
          f"giusto quando risponde {ocr_ok.sum() / max(read.sum(), 1):.0%})")
    P = fused(ALPHA_ZONE1)
    print(f"Fusione fissa alpha={ALPHA_ZONE1} (zona 1): {acc(P):.3f}")
    oracle = ((pv[:n].argmax(1) == y) | ocr_ok).mean()
    print(f"Oracolo (visivo o OCR giusto): {oracle:.3f}")

    # voto di maggioranza per segmento (stesso video, stesso locale)
    seg = defaultdict(list)
    for i, (p, l) in enumerate(test):
        seg[(p.name.split("_t")[0], l)].append(P[i].argmax())
    ok = sum(np.bincount(v).argmax() == pois.index(l) for (_, l), v in seg.items())
    print(f"Voto di maggioranza per segmento: {ok}/{len(seg)}")

    print("Analisi (NON risultati): altri punteggi visivi:",
          " ".join(f"{m}:{acc(softmax(vis[m] / T_VIS)):.3f}" for m in SCORINGS))
    print("Analisi (NON risultati): curva alpha:",
          " ".join(f"{a:.1f}:{acc(fused(a)):.3f}" for a in np.arange(0, 1.01, 0.1)))
    conf = P.max(1)
    print(f"Open-set (analisi): confidenza max, AUROC noti vs sconosciuti = {auroc(conf[:n], conf[n:]):.3f}; "
          f"media noti {conf[:n].mean():.2f}, sconosciuti {conf[n:].mean():.2f}")
    wrong = defaultdict(int)
    for i in np.where(P[:n].argmax(1) != y)[0]:
        wrong[f"{pois[y[i]]}->{pois[P[i].argmax()]}"] += 1
    print("Errori più frequenti:", ", ".join(f"{k}:{v}" for k, v in sorted(wrong.items(), key=lambda x: -x[1])[:8]))

    rows = []
    for i, (p, l) in enumerate(test + unk):
        rows.append({"image": str(p), "true": l, "known": int(i < n),
                     "pred_visual": pois[pv[i].argmax()],
                     "pred_text": pois[txt[i].argmax()] if txt[i].max() > 0 else "nessuna",
                     "pred_fusion": pois[P[i].argmax()], "p_fusion_top1": round(float(conf[i]), 4),
                     "ocr_text": " | ".join(t for t, _ in ocr[i])[:200]})
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Salvato {args.out}")


if __name__ == "__main__":
    main()
