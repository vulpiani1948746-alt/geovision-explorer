"""GeoVision Explorer - ritagli delle scritte per il transfer learning (notebook 05).

Domanda: una scritta letta dall'OCR appartiene a un NEGOZIO (insegna, tenda, vetrina, menu) oppure no
(pubblicità, veicolo, manifesto, altro)? Serve a togliere i falsi nomi del prototipo open world
(es. "Libreria degli Studenti" letto su un manifesto).

Questo file fa solo la parte "dati":
  1. sceglie i video di SVILUPPO (Piazza Bologna resta fuori: è il test sigillato);
  2. prende 1 fotogramma al secondo;
  3. EasyOCR trova dove c'è testo -> riquadri;
  4. unisce i riquadri vicini, li allarga per vedere il contesto, ritaglia;
  5. toglie i doppioni (stessa scritta in secondi vicini) e limita i ritagli per video.

Output (solo sul Mac, ignorato da git): results/transfer/crops/*.jpg + results/transfer/crops.csv
Etichette (piccolo CSV, può andare su git): annotations/sign_labels.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import geovision_openworld as ow

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "transfer"
CROPS_DIR = OUT / "crops"
CROPS_CSV = OUT / "crops.csv"
LABELS_CSV = ROOT / "annotations" / "sign_labels.csv"
NEW = ROOT / "data" / "new_streets"

CLASSES = ["negozio", "pubblicita", "veicolo", "manifesto", "altro"]
SKIP = "scarta"

# Test sigillato: NON si estraggono ritagli da questi file finché il metodo non è congelato
SEALED = {"IMG_6957", "IMG_6958", "IMG_6961", "IMG_6962", "IMG_6963"}       # Piazza Bologna

# Gruppi = strade. Nella validazione una strada intera sta tutta nel train o tutta nel test.
NEW_GROUPS = {
    "esquilino_sanlorenzo": ["IMG_6932", "IMG_6933", "IMG_6934", "IMG_6935", "IMG_6936", "IMG_6937",
                             "IMG_6938", "IMG_6939", "IMG_6940", "IMG_6941", "IMG_6942", "IMG_6943",
                             "IMG_6944", "IMG_6945", "IMG_6946", "IMG_6947", "IMG_6948", "IMG_6949"],
    "via_ariosto": ["IMG_6549", "IMG_6550", "IMG_6556", "IMG_6965"],
    "zona2": ["IMG_6959", "IMG_6960"],
}


def development_sources() -> pd.DataFrame:
    """Elenco delle sorgenti di sviluppo: (nome, gruppo, tipo, percorso)."""
    rows = []
    for d in ["data/rome/day1_2026-12-02_raw", "data/rome/night1_2026-12-04_raw"]:
        for v in sorted((ROOT / d).glob("*.MOV")):
            rows.append({"nome": v.stem, "gruppo": "zona1", "tipo": "video", "path": v})
    z2 = Path.home() / "Downloads/drive-download-20261207T152347Z-1-001/IMG_6879.MOV"
    if z2.exists():
        rows.append({"nome": "IMG_6879", "gruppo": "zona2", "tipo": "video", "path": z2})
    f6881 = ROOT / "results/advanced_demo/frames/IMG_6881"
    if f6881.exists():
        rows.append({"nome": "IMG_6881", "gruppo": "zona2", "tipo": "cartella", "path": f6881})
    for g, names in NEW_GROUPS.items():
        for n in names:
            for ext in (".MOV", ".JPG"):
                p = NEW / f"{n}{ext}"
                if p.exists():
                    rows.append({"nome": n, "gruppo": g, "tipo": "video" if ext == ".MOV" else "foto", "path": p})
    df = pd.DataFrame(rows)
    assert not set(df.nome) & SEALED, "un file del test sigillato è finito nello sviluppo!"
    return df


def unassigned_new_files() -> list[str]:
    """File in data/new_streets che non sono né sviluppo né test sigillato (da assegnare a mano)."""
    known = SEALED | {n for v in NEW_GROUPS.values() for n in v}
    return sorted(p.name for p in NEW.glob("*") if p.stem not in known and p.suffix.upper() in (".MOV", ".JPG", ".HEIC"))


# --------------------------------------------------------------------------------------------
# 1. Fotogrammi: 1 al secondo, 1280 px sul lato lungo (come il resto del progetto)
# --------------------------------------------------------------------------------------------
def frames_every(src: Path, kind: str, every: float = 1.0, side: int = 1280) -> list[Path]:
    import cv2
    out_dir = ow.OUT_DIR / "frames" / src.stem
    if kind == "cartella":
        fr = sorted(src.glob("*.jpg"), key=ow.time_of)
        return _thin(fr, every)
    out_dir.mkdir(parents=True, exist_ok=True)
    if kind == "foto":
        p = out_dir / f"{src.stem}_t000.00s.jpg"
        if not p.exists():
            im = cv2.imread(str(src))
            s = side / max(im.shape[:2])
            cv2.imwrite(str(p), cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        return [p]
    existing = sorted(out_dir.glob("*.jpg"), key=ow.time_of)
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    if existing and ow.time_of(existing[-1]) >= dur - 1.0:      # già estratti (es. zona 1 ogni 0,5 s)
        cap.release()
        return _thin(existing, every)
    paths = []
    for t in np.arange(0, dur - 0.05, every):
        p = out_dir / f"{src.stem}_t{t:06.2f}s.jpg"
        if not p.exists():
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * fps))   # salto diretto: i video 4K a 120 fps sono lenti
            ok, fr = cap.read()
            if not ok:
                break
            s = side / max(fr.shape[:2])
            fr = cv2.resize(fr, (round(fr.shape[1] * s), round(fr.shape[0] * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(p), fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(p)
    cap.release()
    return paths


def _thin(frames: list[Path], every: float) -> list[Path]:
    out, last = [], -1e9
    for f in frames:
        t = ow.time_of(f)
        if t - last >= every - 0.05:
            out.append(f)
            last = t
    return out


# --------------------------------------------------------------------------------------------
# 2. Dai riquadri dell'OCR ai ritagli
# --------------------------------------------------------------------------------------------
def _bbox(quad):
    q = np.array(quad)
    return q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()


def merge_boxes(boxes, gap: float = 0.6):
    """Unisce riquadri vicini (parole della stessa scritta). gap = distanza massima in altezze di riga."""
    bs = [list(b) for b in boxes]
    changed = True
    while changed:
        changed = False
        for i in range(len(bs)):
            for j in range(i + 1, len(bs)):
                a, b = bs[i], bs[j]
                h = max(min(a[3] - a[1], b[3] - b[1]), 1)
                if (a[0] - gap * h <= b[2] and b[0] - gap * h <= a[2] and
                        a[1] - gap * h <= b[3] and b[1] - gap * h <= a[3]):
                    bs[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    bs.pop(j)
                    changed = True
                    break
            if changed:
                break
    return bs


def expand(b, w, h, factor: float = 0.5):
    """Allarga il riquadro: metà della sua altezza (min 20 px) su ogni lato + 25% in larghezza."""
    x0, y0, x1, y1 = b
    bh, bw = y1 - y0, x1 - x0
    px = max(0.25 * bw, factor * bh, 20)
    py = max(factor * bh * 2, 20)
    return (int(max(0, x0 - px)), int(max(0, y0 - py)), int(min(w, x1 + px)), int(min(h, y1 + py)))


def candidate_crops(frame: Path, ocr_items, min_h: int = 10, min_w: int = 16) -> list[dict]:
    import cv2
    im = cv2.imread(str(frame))
    H, W = im.shape[:2]
    boxes, texts = [], []
    for t, c, q in ocr_items:
        x0, y0, x1, y1 = _bbox(q)
        if y1 - y0 >= min_h and x1 - x0 >= min_w:
            boxes.append((x0, y0, x1, y1))
            texts.append((t, c, (x0, y0, x1, y1)))
    out = []
    for b in merge_boxes(boxes):
        inside = [(t, c) for t, c, bb in texts
                  if bb[0] >= b[0] - 1 and bb[1] >= b[1] - 1 and bb[2] <= b[2] + 1 and bb[3] <= b[3] + 1]
        e = expand(b, W, H)
        out.append({"frame": frame, "box": [int(v) for v in b], "crop": e,
                    "ocr_text": " | ".join(t for t, _ in inside),
                    "ocr_conf": round(float(np.mean([c for _, c in inside])), 3) if inside else 0.0})
    return out


def build_crops(per_source: int = 30, sim_dup: float = 0.92, every: float = 1.0, seed: int = 0,
                progress=print) -> pd.DataFrame:
    """Estrae, deduplica e salva i ritagli di sviluppo. Rieseguibile: usa le cache."""
    import cv2
    from PIL import Image
    from geovision_engine import Config, Encoders
    enc = Encoders(Config())
    ocr = ow.OCRCache()
    src = development_sources()
    rng = np.random.default_rng(seed)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(src.itertuples(), 1):
        fr = frames_every(Path(s.path), s.tipo, every)
        items = ocr.read(fr)
        cands = [c for f, it in zip(fr, items) for c in candidate_crops(f, it)]
        if not cands:
            continue
        ims = []
        for c in cands:
            im = cv2.cvtColor(cv2.imread(str(c["frame"])), cv2.COLOR_BGR2RGB)
            x0, y0, x1, y1 = c["crop"]
            ims.append(Image.fromarray(im[y0:y1, x0:x1]))
        emb = enc.embed_clip(ims).numpy()
        # doppioni: stessa scritta in secondi vicini -> embedding CLIP quasi uguali
        order = rng.permutation(len(cands))
        kept = []
        for k in order:
            if all(float(emb[k] @ emb[j]) < sim_dup for j in kept):
                kept.append(k)
            if len(kept) >= per_source:
                break
        for k in sorted(kept, key=lambda k: (ow.time_of(cands[k]["frame"]), cands[k]["box"][0])):
            c = cands[k]
            cid = f"{s.nome}_t{ow.time_of(c['frame']):06.2f}_{c['box'][0]:04d}_{c['box'][1]:04d}"
            p = CROPS_DIR / f"{cid}.jpg"
            ims[k].save(p, quality=92)
            rows.append({"crop_id": cid, "sorgente": s.nome, "gruppo": s.gruppo, "tipo": s.tipo,
                         "t": ow.time_of(c["frame"]), "frame": ow.key_of(c["frame"]),
                         "x0": c["crop"][0], "y0": c["crop"][1], "x1": c["crop"][2], "y1": c["crop"][3],
                         "testo_box": json.dumps(c["box"]), "ocr_text": c["ocr_text"], "ocr_conf": c["ocr_conf"],
                         "candidati_prima_dei_doppioni": len(cands)})
        progress(f"[{i}/{len(src)}] {s.nome} ({s.gruppo}): {len(fr)} fotogrammi, "
                 f"{len(cands)} scritte, {len(kept)} ritagli tenuti")
    df = pd.DataFrame(rows)
    df.to_csv(CROPS_CSV, index=False)
    return df


# --------------------------------------------------------------------------------------------
# 3. Etichette
# --------------------------------------------------------------------------------------------
def load_labels() -> pd.DataFrame:
    if LABELS_CSV.exists():
        return pd.read_csv(LABELS_CSV)
    return pd.DataFrame(columns=["crop_id", "classe", "quando"])


def save_label(crop_id: str, classe: str):
    import datetime
    lab = load_labels()
    lab = lab[lab.crop_id != crop_id]
    lab = pd.concat([lab, pd.DataFrame([{"crop_id": crop_id, "classe": classe,
                                          "quando": datetime.datetime.now().isoformat(timespec="seconds")}])])
    LABELS_CSV.parent.mkdir(parents=True, exist_ok=True)
    lab.to_csv(LABELS_CSV, index=False)


def labeling_order(crops: pd.DataFrame, seed: int = 0) -> list[str]:
    """Ordine mescolato ma alternando le strade: anche fermandosi a metà, tutte sono rappresentate."""
    rng = np.random.default_rng(seed)
    per_group = {g: list(rng.permutation(d.crop_id.values)) for g, d in crops.groupby("gruppo")}
    order = []
    while any(per_group.values()):
        for g in sorted(per_group):
            if per_group[g]:
                order.append(per_group[g].pop())
    return order


def labeling_widget(crops: pd.DataFrame):
    """Strumento per etichettare: un ritaglio alla volta, un clic per classe, salva a ogni clic."""
    import io
    import cv2
    import ipywidgets as W
    from PIL import Image

    order = labeling_order(crops)
    info = crops.set_index("crop_id")
    done = set(load_labels().crop_id)
    state = {"i": next((k for k, c in enumerate(order) if c not in done), len(order)), "hist": []}

    img_crop = W.Image(format="jpeg", layout=W.Layout(max_height="320px", max_width="520px"))
    img_ctx = W.Image(format="jpeg", layout=W.Layout(max_height="240px", max_width="420px"))
    title = W.HTML()
    bar = W.IntProgress(min=0, max=len(order))
    colors = {"negozio": "success", "pubblicita": "warning", "veicolo": "info", "manifesto": "danger",
              "altro": "", SKIP: ""}
    buttons = [W.Button(description=c, button_style=colors[c], layout=W.Layout(width="110px"))
               for c in CLASSES + [SKIP]]
    back = W.Button(description="⟵ indietro", layout=W.Layout(width="110px"))

    def jpeg(arr):
        b = io.BytesIO()
        Image.fromarray(arr).save(b, format="jpeg", quality=85)
        return b.getvalue()

    def show():
        n_done = len(set(load_labels().crop_id))
        bar.value = n_done
        if state["i"] >= len(order):
            title.value = f"<b>Finito!</b> {n_done} ritagli etichettati. Puoi passare alla sezione successiva."
            return
        cid = order[state["i"]]
        r = info.loc[cid]
        im = cv2.cvtColor(cv2.imread(str(ROOT / r.frame)), cv2.COLOR_BGR2RGB)
        x0, y0, x1, y1 = int(r.x0), int(r.y0), int(r.x1), int(r.y1)
        img_crop.value = jpeg(im[y0:y1, x0:x1])
        ctx = im.copy()
        b = json.loads(r.testo_box)
        cv2.rectangle(ctx, (x0, y0), (x1, y1), (255, 0, 0), 4)
        cv2.rectangle(ctx, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
        img_ctx.value = jpeg(cv2.resize(ctx, (ctx.shape[1] // 3, ctx.shape[0] // 3)))
        title.value = (f"<b>{state['i'] + 1} / {len(order)}</b> &nbsp; ({n_done} etichettati) &nbsp;·&nbsp; "
                       f"{r.sorgente}, {r.gruppo}, t = {r.t:.0f} s &nbsp;·&nbsp; "
                       f"OCR ha letto: <code>{str(r.ocr_text)[:80] or '(niente)'}</code>")

    def click(b):
        if state["i"] < len(order):
            save_label(order[state["i"]], b.description)
            state["hist"].append(state["i"])
            state["i"] += 1
            done.add(order[state["hist"][-1]])
            while state["i"] < len(order) and order[state["i"]] in done:
                state["i"] += 1
        show()

    def go_back(_):
        if state["hist"]:
            state["i"] = state["hist"].pop()
        show()

    for b in buttons:
        b.on_click(click)
    back.on_click(go_back)
    show()
    return W.VBox([title, bar, W.HBox([img_crop, img_ctx]), W.HBox(buttons + [back])])


# --------------------------------------------------------------------------------------------
# 4. Transfer learning: carte d'identità (embedding) + classificatori
# --------------------------------------------------------------------------------------------
NON_SHOP = ["pubblicita", "veicolo", "manifesto", "altro"]

# Zero-shot: per ogni classe alcune frasi; CLIP confronta il ritaglio con le frasi (nessun addestramento)
PROMPTS = {
    "negozio": ["a photo of a shop sign", "a storefront with the name of the shop",
                "text on a shop window", "the awning of a shop", "a menu board of a cafe or restaurant"],
    "pubblicita": ["a photo of an advertising billboard", "an advertisement poster",
                   "an advertisement at a bus stop", "a commercial poster of a brand"],
    "veicolo": ["a photo of a van with text on it", "a car license plate", "a bus", "a truck with a logo",
                "a parked car"],
    "manifesto": ["a political poster glued on a wall", "flyers and posters glued on a wall", "a sticker on a pole",
                  "an event poster on a wall"],
    "altro": ["a street name sign", "a house number", "a road traffic sign", "graffiti on a wall",
              "a wall with no text", "an intercom with names"],
}


def labeled_dataset(drop_skip: bool = True) -> pd.DataFrame:
    """Ritagli etichettati con gruppo (strada) e classe binaria."""
    d = load_labels().merge(pd.read_csv(CROPS_CSV), on="crop_id")
    if drop_skip:
        d = d[d.classe != SKIP]
    d = d.reset_index(drop=True)
    d["binaria"] = np.where(d.classe == "negozio", "negozio", "non_negozio")
    return d


def crop_embeddings(kind: str, crop_ids) -> np.ndarray:
    """Embedding L2-normalizzati dei ritagli (cache in results/transfer/emb_<kind>.npz)."""
    from PIL import Image
    f = OUT / f"emb_{kind}.npz"
    cache = dict(np.load(f, allow_pickle=True)) if f.exists() else {"ids": np.array([]), "E": np.zeros((0, 1))}
    have = {c: i for i, c in enumerate(cache["ids"])}
    todo = [c for c in crop_ids if c not in have]
    if todo:
        from geovision_engine import Config, Encoders
        enc = Encoders(Config())
        fn = enc.embed_clip if kind == "clip" else enc.embed_dino
        ims = [Image.open(CROPS_DIR / f"{c}.jpg").convert("RGB") for c in todo]
        new = fn(ims).numpy()
        ids = np.concatenate([cache["ids"], np.array(todo)])
        E = new if len(cache["ids"]) == 0 else np.vstack([cache["E"], new])
        np.savez(f, ids=ids, E=E)
        have = {c: i for i, c in enumerate(ids)}
        cache = {"ids": ids, "E": E}
    return np.stack([cache["E"][have[c]] for c in crop_ids])


def zero_shot_scores(E_clip: np.ndarray) -> np.ndarray:
    """Probabilità CLIP zero-shot sulle 5 classi (ordine CLASSES), media delle frasi di ogni classe."""
    import torch, open_clip
    from geovision_engine import Config, Encoders
    cfg = Config()
    model, _ = Encoders(cfg).clip
    tok = open_clip.get_tokenizer(cfg.clip_arch)
    T = []
    with torch.no_grad():
        for c in CLASSES:
            t = model.encode_text(tok(PROMPTS[c]).to(next(model.parameters()).device)).float().cpu()
            t = t / t.norm(dim=-1, keepdim=True)
            m = t.mean(0)
            T.append((m / m.norm()).numpy())
    logits = 100.0 * E_clip @ np.stack(T).T
    logits -= logits.max(1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(1, keepdims=True)


def _fit_probe(X, y, groups, Cs=(0.1, 0.3, 1, 3, 10), seed=0):
    """Regressione logistica; C scelto con una validazione INTERNA per strada (mai guardando il test)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.model_selection import GroupKFold
    ug = np.unique(groups)
    best, bestC = -1, Cs[2]
    if len(ug) >= 2:
        for C in Cs:
            sc = []
            for tr, va in GroupKFold(n_splits=len(ug)).split(X, y, groups):
                if len(np.unique(y[tr])) < len(np.unique(y)):
                    continue
                m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X[tr], y[tr])
                sc.append(f1_score(y[va], m.predict(X[va]), average="macro"))
            if sc and np.mean(sc) > best:
                best, bestC = np.mean(sc), C
    m = LogisticRegression(C=bestC, class_weight="balanced", max_iter=5000).fit(X, y)
    m.C_scelto = bestC
    return m


def leave_one_street_out(X, y, groups, method: str, P_zero=None):
    """Validazione: a turno una strada intera è il test. Restituisce le predizioni su tutti i ritagli."""
    pred = np.empty(len(y), dtype=object)
    proba = np.zeros(len(y))
    info = []
    for g in np.unique(groups):
        te, tr = groups == g, groups != g
        if method == "zero-shot":
            pred[te] = P_zero[te]
        elif method == "nessun filtro":                 # sistema attuale: ogni scritta è "negozio"
            pred[te] = "negozio"
        else:
            m = _fit_probe(X[tr], y[tr], groups[tr])
            pred[te] = m.predict(X[te])
            if "negozio" in m.classes_:
                proba[te] = m.predict_proba(X[te])[:, list(m.classes_).index("negozio")]
            info.append({"strada_test": g, "C_scelto": m.C_scelto})
    return pred, proba, pd.DataFrame(info)


def few_shot_curve(X, y, groups, ks=(2, 5, 10, 20, 40, None), repeats=10, C=1.0, seed=0):
    """Per ogni k: k esempi per classe dalle strade di train, test sulla strada lasciata fuori."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(seed)
    rows = []
    for k in ks:
        for r in range(repeats if k else 1):
            for g in np.unique(groups):
                tr = np.where(groups != g)[0]
                te = groups == g
                if k:
                    sel = np.concatenate([rng.choice(tr[y[tr] == c], min(k, (y[tr] == c).sum()), replace=False)
                                          for c in np.unique(y[tr])])
                else:
                    sel = tr
                m = LogisticRegression(C=C, class_weight="balanced", max_iter=5000).fit(X[sel], y[sel])
                rows.append({"k": k or "tutti", "ripetizione": r, "strada_test": g,
                             "macro_f1": f1_score(y[te], m.predict(X[te]), average="macro")})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# 5. Il filtro dentro il sistema open world (notebook 06)
# --------------------------------------------------------------------------------------------
def regions_of(frame: Path, items, min_h: int = 10, min_w: int = 16):
    """Come candidate_crops, ma ricorda quali scritte dell'OCR stanno in ogni regione.
    Restituisce [(crop_box, [indici delle scritte])]. Le scritte minuscole non entrano in nessuna regione
    (sono fuori dal tipo di ritagli su cui il filtro è stato addestrato) e il filtro le lascia passare."""
    import cv2
    im = cv2.imread(str(frame))
    H, W = im.shape[:2]
    idx, boxes = [], []
    for i, (t, c, q) in enumerate(items):
        x0, y0, x1, y1 = _bbox(q)
        if y1 - y0 >= min_h and x1 - x0 >= min_w:
            idx.append(i)
            boxes.append((x0, y0, x1, y1))
    out = []
    for b in merge_boxes(boxes):
        inside = [i for i, bb in zip(idx, boxes)
                  if bb[0] >= b[0] - 1 and bb[1] >= b[1] - 1 and bb[2] <= b[2] + 1 and bb[3] <= b[3] + 1]
        out.append((expand(b, W, H), inside))
    return out


class RegionEmbeddings:
    """Embedding CLIP+DINOv2 delle regioni di testo dei fotogrammi, con cache su disco."""

    def __init__(self):
        self.file = OUT / "emb_regioni.npz"
        self.data = {}
        if self.file.exists():
            z = np.load(self.file, allow_pickle=True)
            self.data = dict(zip(z["keys"], z["E"]))
        self.enc = None

    def get(self, frame: Path, boxes) -> np.ndarray:
        from PIL import Image
        keys = [f"{ow.key_of(frame)}|{','.join(map(str, b))}" for b in boxes]
        todo = [(k, b) for k, b in zip(keys, boxes) if k not in self.data]
        if todo:
            if self.enc is None:
                from geovision_engine import Config, Encoders
                self.enc = Encoders(Config())
            im = Image.open(frame).convert("RGB")
            ims = [im.crop(tuple(b)) for _, b in todo]
            E = np.hstack([self.enc.embed_clip(ims).numpy(), self.enc.embed_dino(ims).numpy()])
            for (k, _), e in zip(todo, E):
                self.data[k] = e
            self._dirty = True
        return np.stack([self.data[k] for k in keys]) if keys else np.zeros((0, 1280))

    def save(self):
        if getattr(self, "_dirty", False):
            ks = list(self.data)
            np.savez(self.file, keys=np.array(ks), E=np.stack([self.data[k] for k in ks]))
            self._dirty = False


class ShopFilter:
    """Linear probe CLIP+DINOv2 "negozio / non negozio" + soglia.

    fit(): addestra SOLO sulle strade indicate. La soglia è scelta sulle predizioni "fuori strada"
    (leave-one-street-out interno alle strade di train) in modo da tenere `keep` delle scritte dei negozi."""

    def __init__(self, keep: float = 0.95):
        self.keep = keep

    def fit(self, train_groups):
        d = labeled_dataset()
        d = d[d.gruppo.isin(train_groups)].reset_index(drop=True)
        X = np.hstack([crop_embeddings("clip", d.crop_id.tolist()), crop_embeddings("dino", d.crop_id.tolist())])
        y, g = d.binaria.values, d.gruppo.values
        _, oof, _ = leave_one_street_out(X, y, g, "probe")
        self.threshold = float(np.quantile(oof[y == "negozio"], 1 - self.keep))
        self.model = _fit_probe(X, y, g)
        self.train_groups = sorted(train_groups)
        self.n_train = len(d)
        return self

    def p_shop(self, E: np.ndarray) -> np.ndarray:
        if len(E) == 0:
            return np.zeros(0)
        return self.model.predict_proba(E)[:, list(self.model.classes_).index("negozio")]

    def apply(self, frames, ocr, store: RegionEmbeddings):
        """Toglie dall'OCR le scritte che stanno in regioni giudicate "non negozio".
        Restituisce (ocr filtrato, tabella di tutte le regioni con la loro probabilità)."""
        new, log = [], []
        for f, items in zip(frames, ocr):
            regs = regions_of(f, items)
            p = self.p_shop(store.get(f, [b for b, _ in regs]))
            drop = set()
            for (b, inside), pi in zip(regs, p):
                keep = pi >= self.threshold
                if not keep:
                    drop.update(inside)
                log.append({"frame": f.name, "t": ow.time_of(f), "box": b, "p_negozio": float(pi), "tenuta": keep,
                            "testo": " | ".join(items[i][0] for i in inside)})
            new.append([it for i, it in enumerate(items) if i not in drop])
        store.save()
        return new, pd.DataFrame(log)
