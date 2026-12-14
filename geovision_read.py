"""GeoVision Explorer - fase 2: leggere meglio le insegne con Computer Vision classica (notebook 07).

L'OCR resta EasyOCR (pre-addestrato, non lo modifichiamo). Miglioriamo l'IMMAGINE che gli diamo:
  - CLAHE: contrasto locale sul canale di luminosità (spazio colore LAB);
  - gamma automatica: schiarisce i fotogrammi bui senza bruciare le luci;
  - ingrandimento: le lettere piccole diventano abbastanza alte per il riconoscitore;
  - raddrizzamento: rotazione stimata con minAreaRect + ricerca di una deformazione (shear) per le insegne
    viste di sbieco; si tiene la versione che EasyOCR legge con più confidenza ("rilettura").

Due valutazioni:
  A. ritagli di insegne con il TESTO VERO scritto a mano -> CER (percentuale di lettere sbagliate);
  B. sistema intero (notebook 04 + filtro del 06) -> nomi di negozi trovati / sbagliati.

Tutti i parametri sono fissati PRIMA di guardare i risultati (valori standard), e non vengono ritoccati.
"""
from __future__ import annotations

import json
import unicodedata
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import geovision_openworld as ow
import geovision_signs as gs

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "phase2"
CACHE = OUT / "cache"
GT_CSV = ROOT / "annotations" / "sign_text_gt.csv"
SELECTION_CSV = OUT / "gt_selection.csv"
ILLEGIBLE = "#illeggibile"

NIGHT_SOURCES = {"IMG_6879", "IMG_6881", "IMG_6959", "IMG_6960"} | {
    p.stem for p in (ROOT / "data/rome/night1_2026-12-04_raw").glob("*.MOV")}

# parametri fissati a priori (valori standard), mai ritoccati guardando i risultati
CLAHE_CLIP, CLAHE_TILES = 2.0, 8
GAMMA_TARGET = 0.45          # luminosità media desiderata (0-1)
DARK_L = 0.45                # "buia" se la luminosità media è sotto: a metà tra sera (mediana 0,23) e giorno (min ~0,67)
REREAD_CONF = 0.6            # si rilegge una scritta solo se EasyOCR è poco sicuro
SHEARS = (-0.6, -0.3, 0.3, 0.6)
MIN_TEXT_H = 48              # altezza minima (px) delle lettere da dare al riconoscitore


# --------------------------------------------------------------------------------------------
# 1. Tecniche (immagine BGR -> immagine BGR)
# --------------------------------------------------------------------------------------------
def mean_luma(im) -> float:
    return float(cv2.cvtColor(im, cv2.COLOR_BGR2LAB)[..., 0].mean() / 255.0)


def clahe(im, clip=CLAHE_CLIP, tiles=CLAHE_TILES):
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tiles, tiles)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamma_auto(im, target=GAMMA_TARGET):
    """Correzione gamma che porta la luminosità media verso `target`; solo per schiarire."""
    m = max(mean_luma(im), 1e-3)
    if m >= target:
        return im
    g = np.log(target) / np.log(m)               # < 1: schiarisce le zone scure più di quelle chiare
    lut = np.clip(((np.arange(256) / 255.0) ** g) * 255, 0, 255).astype(np.uint8)
    return cv2.LUT(im, lut)


def night(im):
    """Solo se l'immagine è buia: gamma automatica + CLAHE. Le immagini di giorno restano uguali."""
    return clahe(gamma_auto(im)) if mean_luma(im) < DARK_L else im


def upscale(im, min_h=MIN_TEXT_H, max_f=4.0):
    f = min(max_f, max(1.0, min_h / max(im.shape[0], 1)))
    return cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC) if f > 1 else im


def text_angle(gray) -> float:
    """Inclinazione della riga di testo (gradi) con minAreaRect sui pixel 'lettera' (soglia di Otsu)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if bw.mean() > 127:                          # le lettere devono essere la parte minoritaria
        bw = 255 - bw
    pts = cv2.findNonZero(bw)
    if pts is None or len(pts) < 20:
        return 0.0
    (_, _), (w, h), a = cv2.minAreaRect(pts)
    if w < h:
        a = a - 90
    a = ((a + 45) % 90) - 45
    return float(a) if 3 <= abs(a) <= 40 else 0.0


def rotate(im, angle):
    h, w = im.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(im, M, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def shear(im, k):
    """Deformazione verticale: compensa le insegne viste di sbieco (righe che salgono o scendono)."""
    h, w = im.shape[:2]
    M = np.float32([[1, 0, 0], [k, 1, max(0, -k) * w]])
    return cv2.warpAffine(im, M, (w, int(h + abs(k) * w)), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def rectifications(im):
    """Candidati di raddrizzamento: originale, rotazione stimata, e alcune deformazioni (shear)."""
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    a = text_angle(gray)
    base = rotate(im, a) if a else im
    out = [("originale", im)]
    if a:
        out.append((f"rotazione {a:+.0f}°", base))
    out += [(f"shear {k:+.1f}", shear(base, k)) for k in SHEARS]
    return out


def warp_quad(frame, quad, margin=0.15):
    """Omografia: porta il quadrilatero del testo (4 angoli di EasyOCR) in un rettangolo dritto."""
    q = np.array(quad, dtype=np.float32)
    w = int(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3])))
    h = int(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])))
    if w < 4 or h < 4:
        return None
    m = margin * h
    dst = np.float32([[m, m], [w + m, m], [w + m, h + m], [m, h + m]])
    H = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(frame, H, (int(w + 2 * m), int(h + 2 * m)), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------------------------------
# 2. Lettura
# --------------------------------------------------------------------------------------------
_READER = None


def reader():
    global _READER
    if _READER is None:
        _READER = ow.OCRCache().reader
    return _READER


def read_image(im) -> list:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = reader().readtext(im)
    return [(t, float(c), [[float(x), float(y)] for x, y in b]) for b, t, c in res]


def read_line(im) -> tuple[str, float]:
    """Riconosce UNA riga di testo già ritagliata (nessuna ricerca di riquadri)."""
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = reader().recognize(g)
    if not res:
        return "", 0.0
    return " ".join(t for _, t, _ in res), float(np.mean([c for _, _, c in res]))


def reread(frame_im, item):
    """Rilettura di una scritta poco sicura: omografia sul suo quadrilatero, ingrandimento, contrasto,
    poi si provano i raddrizzamenti e si tiene la lettura con confidenza più alta."""
    t0, c0, quad = item
    w = warp_quad(frame_im, quad)
    if w is None:
        return item, "originale"
    w = clahe(gamma_auto(upscale(w)))
    best = (t0, c0, "originale")
    for name, cand in rectifications(w):
        t, c = read_line(cand)
        if c > best[1] and len(gs_norm(t)) >= 2:
            best = (t, c, name)
    return (best[0], best[1], quad), best[2]


def gs_norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())


# --------------------------------------------------------------------------------------------
# 3. Varianti sul fotogramma intero (valutazione B), con cache
# --------------------------------------------------------------------------------------------
VARIANTS = {
    "base": "EasyOCR così com'è",
    "clahe": "CLAHE su tutto il fotogramma",
    "notte": "solo fotogrammi bui: gamma automatica + CLAHE",
    "rilettura": "scritte poco sicure: omografia + ingrandimento + contrasto + raddrizzamento, si rilegge",
    "notte+rilettura": "le due cose insieme",
}


class VariantOCR:
    def __init__(self, variant: str):
        assert variant in VARIANTS
        self.variant = variant
        self.base = ow.OCRCache()
        self.file = CACHE / f"ocr_{variant.replace('+', '_')}.json"
        self.data = json.loads(self.file.read_text()) if self.file.exists() else {}

    def _save(self):
        CACHE.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(self.data, ensure_ascii=False))

    def read(self, frames, progress=None) -> list[list]:
        base_items = self.base.read(frames)
        if self.variant == "base":
            return base_items
        if self.variant == "notte+rilettura":
            first = VariantOCR("notte").read(frames, progress)
        out, n_new = [], 0
        for i, (f, items) in enumerate(zip(frames, base_items)):
            k = ow.key_of(f)
            if k not in self.data:
                im = cv2.imread(str(f))
                if self.variant == "clahe":
                    self.data[k] = read_image(clahe(im))
                elif self.variant == "notte":
                    self.data[k] = read_image(night(im)) if mean_luma(im) < DARK_L else items
                else:
                    src = first[i] if self.variant == "notte+rilettura" else items
                    im2 = night(im) if self.variant == "notte+rilettura" else im
                    self.data[k] = [list(reread(im2, it)[0]) if it[1] < REREAD_CONF else it for it in src]
                n_new += 1
                if n_new % 50 == 0:
                    self._save()
                    if progress:
                        progress(i + 1, len(frames))
            out.append(self.data[k])
        if n_new:
            self._save()
        return out


# --------------------------------------------------------------------------------------------
# 4. Testo vero dei ritagli (valutazione A)
# --------------------------------------------------------------------------------------------
def select_for_gt(n_day=60, n_night=60, per_source=3, seed=0) -> pd.DataFrame:
    """Ritagli etichettati 'negozio', metà di giorno e metà di sera, al massimo `per_source` per video."""
    if SELECTION_CSV.exists():
        return pd.read_csv(SELECTION_CSV)
    d = gs.load_labels().merge(pd.read_csv(gs.CROPS_CSV), on="crop_id")
    d = d[d.classe == "negozio"].sample(frac=1, random_state=seed)
    d["sera"] = d.sorgente.isin(NIGHT_SOURCES)
    d = d.groupby("sorgente", group_keys=False).head(per_source)
    sel = pd.concat([d[~d.sera].head(n_day), d[d.sera].head(n_night)]).sample(frac=1, random_state=seed)
    OUT.mkdir(parents=True, exist_ok=True)
    sel.to_csv(SELECTION_CSV, index=False)
    return sel


def text_region(row, margin=0.25):
    """Il riquadro verde (dove EasyOCR ha visto testo), con un piccolo margine."""
    im = cv2.imread(str(ROOT / row.frame))
    b = json.loads(row.testo_box)
    h = b[3] - b[1]
    H, W = im.shape[:2]
    x0, y0 = int(max(0, b[0] - margin * h)), int(max(0, b[1] - margin * h))
    x1, y1 = int(min(W, b[2] + margin * h)), int(min(H, b[3] + margin * h))
    return im[y0:y1, x0:x1], im


def load_gt() -> pd.DataFrame:
    return pd.read_csv(GT_CSV, keep_default_na=False) if GT_CSV.exists() else pd.DataFrame(columns=["crop_id", "testo"])


def save_gt(crop_id, testo):
    g = load_gt()
    g = pd.concat([g[g.crop_id != crop_id], pd.DataFrame([{"crop_id": crop_id, "testo": testo}])])
    GT_CSV.parent.mkdir(parents=True, exist_ok=True)
    g.to_csv(GT_CSV, index=False)


def transcription_widget(sel: pd.DataFrame):
    """Un ritaglio alla volta: scrivi il testo che leggi nel riquadro verde, poi 'salva'."""
    import io
    import ipywidgets as W
    from PIL import Image

    ids = sel.crop_id.tolist()
    info = sel.set_index("crop_id")
    done = set(load_gt().crop_id)
    st = {"i": next((k for k, c in enumerate(ids) if c not in done), len(ids)), "hist": []}
    img_big = W.Image(format="jpeg", layout=W.Layout(max_width="640px", max_height="260px"))
    img_ctx = W.Image(format="jpeg", layout=W.Layout(max_width="420px", max_height="240px"))
    title, bar = W.HTML(), W.IntProgress(min=0, max=len(ids))
    box = W.Text(placeholder="scrivi qui il testo del riquadro verde", layout=W.Layout(width="420px"))
    b_save = W.Button(description="salva", button_style="success")
    b_ill = W.Button(description="illeggibile anche a occhio", layout=W.Layout(width="200px"))
    b_back = W.Button(description="⟵ indietro")

    def jpeg(rgb):
        bio = io.BytesIO()
        Image.fromarray(rgb).save(bio, format="jpeg", quality=88)
        return bio.getvalue()

    def show():
        bar.value = len(set(load_gt().crop_id))
        if st["i"] >= len(ids):
            title.value = f"<b>Finito!</b> {bar.value} ritagli trascritti."
            return
        r = info.loc[ids[st["i"]]]
        reg, im = text_region(r)
        reg = cv2.cvtColor(upscale(reg, min_h=200, max_f=6), cv2.COLOR_BGR2RGB)
        img_big.value = jpeg(reg)
        ctx = im.copy()
        b = json.loads(r.testo_box)
        cv2.rectangle(ctx, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 3)
        img_ctx.value = jpeg(cv2.cvtColor(cv2.resize(ctx, (ctx.shape[1] // 3, ctx.shape[0] // 3)), cv2.COLOR_BGR2RGB))
        prev = load_gt().set_index("crop_id").testo.to_dict().get(ids[st["i"]], "")
        box.value = "" if prev == ILLEGIBLE else prev
        title.value = (f"<b>{st['i'] + 1} / {len(ids)}</b> ({bar.value} fatti) · {r.sorgente} · "
                       f"{'sera' if r.sorgente in NIGHT_SOURCES else 'giorno'}")

    def nxt(text):
        if st["i"] >= len(ids):                      # già finito: niente da salvare
            show()
            return
        save_gt(ids[st["i"]], text)
        st["hist"].append(st["i"])
        st["i"] += 1
        show()

    b_save.on_click(lambda _: nxt(box.value.strip()) if box.value.strip() else None)
    b_ill.on_click(lambda _: nxt(ILLEGIBLE))

    def back(_):
        if st["hist"]:
            st["i"] = st["hist"].pop()
        show()

    b_back.on_click(back)
    show()
    return W.VBox([title, bar, img_big, W.HBox([box, b_save, b_ill, b_back]), img_ctx])


# --------------------------------------------------------------------------------------------
# 5. Metriche
# --------------------------------------------------------------------------------------------
def cer(pred: str, truth: str) -> float:
    """Character Error Rate: modifiche (inserire/togliere/cambiare una lettera) / lettere vere.
    Si confrontano solo lettere e cifre, in minuscolo e senza accenti (spazi e punteggiatura non contano)."""
    from rapidfuzz.distance import Levenshtein
    p, t = gs_norm(pred), gs_norm(truth)
    return Levenshtein.distance(p, t) / max(len(t), 1)


def words_found(pred: str, truth: str, thr=80) -> float:
    """Quota delle parole vere (3+ lettere) ritrovate nella lettura (rapidfuzz >= thr)."""
    from rapidfuzz import fuzz
    tw = [gs_norm(w) for w in str(truth).split() if len(gs_norm(w)) >= 3]
    pw = [gs_norm(w) for w in str(pred).split() if gs_norm(w)]
    if not tw:
        return np.nan
    return float(np.mean([any(fuzz.ratio(a, b) >= thr for b in pw) for a in tw]))


def read_region(reg, method: str) -> str:
    """Lettura di un ritaglio con un metodo (valutazione A)."""
    if method == "base":
        items = read_image(reg)
    elif method == "clahe":
        items = read_image(clahe(reg))
    elif method == "notte":
        items = read_image(night(reg))
    elif method == "ingrandimento":
        items = read_image(upscale(reg, min_h=96))
    elif method in ("rilettura", "tutto"):
        im = night(reg) if method == "tutto" else reg
        items = read_image(im)
        items = [reread(im, it)[0] if it[1] < REREAD_CONF else it for it in items]
        if not items:                                   # nessun riquadro trovato: si prova la regione intera
            t, c = max((read_line(cand) for _, cand in rectifications(clahe(gamma_auto(upscale(im))))),
                       key=lambda x: x[1])
            items = [(t, c, [[0, 0], [1, 0], [1, 1], [0, 1]])] if t else []
    else:
        raise ValueError(method)
    items = sorted(items, key=lambda it: (round(np.mean([p[1] for p in it[2]]) / 20), np.mean([p[0] for p in it[2]])))
    return " ".join(t for t, _, _ in items)


CROP_METHODS = ["base", "clahe", "notte", "ingrandimento", "rilettura", "tutto"]


def cer_inside(pred: str, truth: str) -> float:
    """Come il CER, ma il testo IN PIÙ letto dall'OCR non conta: si cerca il pezzo della lettura più simile
    al testo vero (allineamento con inizio e fine liberi nella lettura). Misura solo le lettere vere
    mancate o sbagliate, cioè quello che serve al confronto con i nomi della mappa."""
    p, t = gs_norm(pred), gs_norm(truth)
    if not t:
        return np.nan
    prev = [0] * (len(p) + 1)                      # inizio libero: costo 0 per qualsiasi punto di partenza
    for i in range(1, len(t) + 1):
        cur = [i] + [0] * len(p)
        for j in range(1, len(p) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (t[i - 1] != p[j - 1]))
        prev = cur
    return min(prev) / len(t)                      # fine libera
