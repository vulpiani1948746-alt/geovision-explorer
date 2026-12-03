"""Baseline OCR-only: legge le insegne con EasyOCR e le confronta con i nomi dei locali.

Per ogni immagine di test:
  1. EasyOCR trova le scritte e restituisce testo + confidenza (cache in results/ocr_cache.json).
  2. Il testo viene normalizzato (minuscole, niente accenti/punteggiatura) e diviso in parole.
  3. Ogni locale ha una lista di parole chiave (annotations/poi_names.csv). Per ogni parola chiave
     si cerca la parola letta più simile (rapidfuzz, soglia --min-sim).
  4. Punteggio del locale = somma su parole chiave di  idf(parola) * similarità * confidenza OCR.
     idf abbassa il peso delle parole comuni a più locali (es. "gelateria", "bar").
  5. Predizione = locale con punteggio massimo; se nessuna parola corrisponde -> "nessuna" (astensione).

I locali considerati sono solo quelli presenti nelle cartelle di reference (stesso database della
baseline visiva), così i due metodi sono confrontabili.
"""
import argparse
import csv
import json
import math
import re
import unicodedata
from pathlib import Path

from rapidfuzz import fuzz

EXTS = {".jpg", ".jpeg", ".png"}


def normalize(text: str):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return [w for w in re.split(r"[^a-z0-9]+", text) if len(w) >= 3]


def load_pois(names_csv: str, known: set):
    pois = {}
    for r in csv.DictReader(open(names_csv, encoding="utf-8")):
        if r["poi_id"] in known:
            words = {w for kw in r["keywords"].split(";") for w in normalize(kw)}
            words |= set(normalize(r["name"]))
            pois[r["poi_id"]] = words
    df = {}
    for words in pois.values():
        for w in words:
            df[w] = df.get(w, 0) + 1
    n = len(pois)
    idf = {w: math.log(1 + n / c) for w, c in df.items()}
    return pois, idf


def score(ocr, pois, idf, min_sim):
    """ocr: lista di (testo, confidenza). Restituisce {poi: punteggio}."""
    tokens = [(w, c) for text, c in ocr for w in normalize(text)]
    scores = {}
    for poi, words in pois.items():
        s = 0.0
        for w in words:
            best = 0.0
            for t, c in tokens:
                sim = fuzz.ratio(w, t) / 100
                if sim >= min_sim:
                    best = max(best, sim * c)
            s += idf[w] * best
        scores[poi] = s
    return scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="data/rome_reference")
    ap.add_argument("--test", default="data/rome_test")
    ap.add_argument("--names", default="annotations/poi_names.csv")
    ap.add_argument("--min-sim", type=float, default=0.8)
    ap.add_argument("--cache", default="results/ocr_cache.json")
    ap.add_argument("--out", default="results/rome_ocr.csv")
    args = ap.parse_args()

    known = {d.name for d in Path(args.reference).iterdir() if d.is_dir()}
    pois, idf = load_pois(args.names, known)
    test = [(p, d.name) for d in sorted(Path(args.test).iterdir()) if d.is_dir()
            for p in sorted(d.iterdir()) if p.suffix.lower() in EXTS]

    cache_path = Path(args.cache)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [p for p, _ in test if str(p) not in cache]
    if todo:
        import easyocr  # import lento: solo se serve
        reader = easyocr.Reader(["en", "it"], gpu=True, verbose=False)
        for i, p in enumerate(todo, 1):
            res = reader.readtext(str(p))
            cache[str(p)] = [(text, float(conf)) for _, text, conf in res]
            if i % 25 == 0 or i == len(todo):
                print(f"OCR {i}/{len(todo)}")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(json.dumps(cache, ensure_ascii=False))

    rows, correct, answered, ok_answered = [], 0, 0, 0
    for path, true in test:
        ocr = cache[str(path)]
        s = score(ocr, pois, idf, args.min_sim)
        ranked = sorted(s, key=s.get, reverse=True)
        pred = ranked[0] if s[ranked[0]] > 0 else "nessuna"
        if pred != "nessuna":
            answered += 1
            ok_answered += pred == true
        correct += pred == true
        rows.append({
            "image": str(path), "true": true, "pred": pred, "correct": int(pred == true),
            "top1_score": round(s[ranked[0]], 4),
            "margin_top1_top2": round(s[ranked[0]] - s[ranked[1]], 4),
            "top3": "|".join(f"{p}:{s[p]:.2f}" for p in ranked[:3]),
            "ocr_text": " | ".join(t for t, _ in ocr),
        })

    n = len(test)
    print(f"Locali nel database: {len(pois)}, immagini di test: {n}")
    print(f"Top-1 accuracy (astensione = errore): {correct / n:.3f} ({correct}/{n})")
    print(f"Copertura (immagini con almeno un nome riconosciuto): {answered / n:.3f} ({answered}/{n})")
    if answered:
        print(f"Accuracy quando risponde: {ok_answered / answered:.3f} ({ok_answered}/{answered})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Risultati per immagine salvati in {out}")


if __name__ == "__main__":
    main()
