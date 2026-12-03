"""Baseline visual-only: retrieval con embedding OpenCLIP e similarità coseno.

Per ogni immagine di test:
  - calcola la similarità con tutte le immagini di riferimento,
  - tiene il punteggio massimo per ciascun luogo,
  - predice il luogo con punteggio più alto (closed-set).

Il punteggio è una similarità coseno, NON una probabilità calibrata.
Output: accuracy top-1 / Recall@K a terminale e results/baseline_visual.csv.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def list_images(root: Path):
    """Restituisce [(path, etichetta)], dove l'etichetta è il nome della sottocartella."""
    items = []
    for place_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        for p in sorted(place_dir.iterdir()):
            if p.suffix.lower() in EXTS:
                items.append((p, place_dir.name))
    return items


@torch.no_grad()
def embed(paths, model, preprocess, device, batch_size=16):
    feats = []
    for i in range(0, len(paths), batch_size):
        batch = torch.stack(
            [preprocess(Image.open(p).convert("RGB")) for p in paths[i : i + batch_size]]
        ).to(device)
        f = model.encode_image(batch).float()
        feats.append(f / f.norm(dim=-1, keepdim=True))
    return torch.cat(feats)


SCORINGS = ["max", "mean", "centered", "csls"]


def score_places(test_feats, ref_feats, ref_labels, places, method="max", k=5):
    """Punteggio di ogni luogo per ogni immagine di test. Tutti i metodi usano solo le foto
    di riferimento (mai le etichette o le immagini di test) per correggere i punteggi.

    max       similarità massima con le foto del luogo (baseline)
    mean      similarità con la media delle foto del luogo (prototipo)
    centered  come max, dopo aver sottratto agli embedding la media delle foto di riferimento
              (toglie la componente "strada generica" comune a tutte le foto)
    csls      come max, ma a ogni foto di riferimento si sottrae la sua "genericità":
              similarità media con le k foto più simili di ALTRI luoghi (riduce l'hubness)
    """
    labels = np.array(ref_labels)
    if method == "centered":
        mu = ref_feats.mean(dim=0, keepdim=True)
        ref_feats = ref_feats - mu
        test_feats = test_feats - mu
        ref_feats = ref_feats / ref_feats.norm(dim=-1, keepdim=True)
        test_feats = test_feats / test_feats.norm(dim=-1, keepdim=True)
    sims = test_feats @ ref_feats.T
    if method == "csls":
        rr = ref_feats @ ref_feats.T
        hub = torch.zeros(len(labels), device=rr.device)
        for j in range(len(labels)):
            other = rr[j, torch.from_numpy(labels != labels[j]).to(rr.device)]
            hub[j] = other.topk(min(k, len(other))).values.mean()
        sims = sims - hub.unsqueeze(0)
    cols = []
    for pl in places:
        idx = torch.from_numpy(np.where(labels == pl)[0]).to(sims.device)
        if method == "mean":
            proto = ref_feats[idx].mean(dim=0)
            cols.append(test_feats @ (proto / proto.norm()))
        else:
            cols.append(sims[:, idx].max(dim=1).values)
    return torch.stack(cols, dim=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", default="data/mms_reference")
    ap.add_argument("--test", default="data/mms_test")
    ap.add_argument("--model", default="ViT-B-32")
    ap.add_argument("--pretrained", default="laion2b_s34b_b79k")
    ap.add_argument("--k", type=int, default=3, help="K per Recall@K")
    ap.add_argument("--out", default="results/baseline_visual.csv")
    ap.add_argument("--scoring", choices=SCORINGS, default="max")
    args = ap.parse_args()

    device = pick_device()
    print(f"Device: {device}")
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained
    )
    model = model.to(device).eval()

    ref = list_images(Path(args.reference))
    test = list_images(Path(args.test))
    if not ref or not test:
        raise SystemExit("Nessuna immagine trovata: eseguire prima prepare_dataset.py")
    places = sorted({lbl for _, lbl in ref})
    print(f"Reference: {len(ref)} immagini, Test: {len(test)} immagini, Luoghi: {len(places)}")

    ref_feats = embed([p for p, _ in ref], model, preprocess, device)
    test_feats = embed([p for p, _ in test], model, preprocess, device)
    ref_labels = [lbl for _, lbl in ref]
    place_scores = score_places(test_feats, ref_feats, ref_labels, places, args.scoring)
    print(f"Scoring: {args.scoring}")

    k = min(args.k, len(places))
    top1_ok = topk_ok = 0
    rows = []
    for i, (path, true) in enumerate(test):
        order = place_scores[i].argsort(descending=True).tolist()
        ranked = [places[j] for j in order]
        pred = ranked[0]
        top1_ok += pred == true
        topk_ok += true in ranked[:k]
        s = place_scores[i]
        margin = (s[order[0]] - s[order[1]]).item() if len(order) > 1 else float("nan")
        rows.append({
            "image": str(path),
            "true": true,
            "pred": pred,
            "correct": int(pred == true),
            "top1_score": round(s[order[0]].item(), 4),
            "margin_top1_top2": round(margin, 4),
            f"top{k}": "|".join(ranked[:k]),
        })

    n = len(test)
    print(f"Top-1 accuracy: {top1_ok / n:.3f} ({top1_ok}/{n})")
    print(f"Recall@{k}:      {topk_ok / n:.3f} ({topk_ok}/{n})")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Risultati per immagine salvati in {out}")


if __name__ == "__main__":
    main()
