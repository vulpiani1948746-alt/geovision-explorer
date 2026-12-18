"""GeoVision Explorer - demo per la LIM: stessa demo di geovision_demo.py, con grafica più leggibile
da lontano e volti e targhe sfocati.

Cosa cambia rispetto a geovision_demo.py (che resta com'è):
  - colori molto contrastanti su fondo quasi nero, un colore diverso per ogni parte dello schermo;
  - scritte più grandi (niente sotto i 26 px) e niente grigio scuro su nero;
  - video un po' più piccolo per fare spazio a una colonna di destra più larga;
  - volti e targhe sfocati PRIMA di disegnare (le insegne usate dal sistema non si toccano).
I risultati mostrati sono gli stessi: arrivano dall'esito salvato del test (results/phase4/esito.pkl).

  python geovision_demo_lim.py anteprima   alcune immagini di controllo (dai fotogrammi salvati ogni 0,5 s)
  python geovision_demo_lim.py             crea results/demo_finale/demo_geovision_lim.mp4 (servono i .MOV)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

import geovision_demo as gd
from demo_live import font

ROOT = gd.ROOT
OUT = gd.OUT
W, H = gd.W, gd.H

# ---- colori (RGB) ---------------------------------------------------------------------------------
BG = (8, 10, 16)              # quasi nero
CARD = (24, 28, 40)
LINE = (70, 78, 98)
WHITE = (255, 255, 255)
LIGHT = (214, 220, 232)       # testo secondario: chiaro, non grigio scuro
CYAN = (0, 214, 255)          # database di foto
YELLOW = (255, 214, 0)        # insegna e mappa
GREEN = (60, 230, 120)        # GPS ok / abbastanza sicuro
RED = (255, 76, 76)           # GPS: scartato
VIOLET = (190, 150, 255)      # note scritte da noi
INK = (8, 10, 16)             # testo scuro su fondo colorato
COL = {"database": CYAN, "mappa": YELLOW}
SRC = {"database": "riconosciuto dalle FOTO", "mappa": "letto sull'INSEGNA + MAPPA"}

# ---- impaginazione ---------------------------------------------------------------------------------
VX, VY, VW, VH = 28, 112, 1280, 720        # video
CX, CW = 1336, 556                          # colonna di destra
PAD = 30


def _fit(dr, text, width, size, weight="heavy", low=26):
    while size > low and dr.textlength(text, font=font(size, weight)) > width:
        size -= 2
    return font(size, weight)


def _card(dr, y, h, color, title):
    dr.rounded_rectangle([CX, y, CX + CW, y + h], radius=18, fill=CARD, outline=color, width=4)
    dr.rounded_rectangle([CX, y, CX + CW, y + 52], radius=18, fill=color)
    dr.rectangle([CX, y + 30, CX + CW, y + 52], fill=color)
    dr.text((CX + PAD, y + 9), title, font=font(30, "heavy"), fill=INK)


def _outline_poly(dr, p, color, width):
    dr.line(p + [p[0]], fill=INK, width=width + 6, joint="curve")
    dr.line(p + [p[0]], fill=color, width=width, joint="curve")


# ---- sfocatura -------------------------------------------------------------------------------------
def blur_regions(frame, boxes, protect=()):
    """Sfoca i riquadri (x1, y1, x2, y2 in pixel del fotogramma) con una sfocatura forte e bordi morbidi.
    I riquadri che coprono per più del 30% un'insegna protetta vengono saltati."""
    out = frame.copy()
    h, w = frame.shape[:2]
    for x1, y1, x2, y2 in boxes:
        if any(_overlap((x1, y1, x2, y2), q) > 0.3 for q in protect):
            continue
        mx, my = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
        a, b = int(max(0, x1 - mx)), int(max(0, y1 - my))
        c, d = int(min(w, x2 + mx)), int(min(h, y2 + my))
        if c - a < 4 or d - b < 4:
            continue
        roi = out[b:d, a:c]
        k = max(21, (max(c - a, d - b) // 2) | 1)
        small = cv2.resize(roi, (max(1, (c - a) // 14), max(1, (d - b) // 14)), interpolation=cv2.INTER_AREA)
        blurred = cv2.GaussianBlur(cv2.resize(small, (c - a, d - b), interpolation=cv2.INTER_LINEAR), (k, k), 0)
        mask = np.zeros((d - b, c - a), np.float32)                     # centro pieno, solo i bordi sfumati
        ex, ey = int(0.08 * (c - a)), int(0.08 * (d - b))
        cv2.rectangle(mask, (ex, ey), (c - a - 1 - ex, d - b - 1 - ey), 1, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(1.5, min(c - a, d - b) / 18))[..., None]
        out[b:d, a:c] = (blurred * mask + roi * (1 - mask)).astype(np.uint8)
    return out


def _overlap(a, b):
    """Quota del riquadro a coperta dal riquadro b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


def sign_boxes(r, frame_w):
    """Riquadri delle insegne lette dal sistema, in pixel del fotogramma (le coordinate salvate sono su 1280)."""
    s = frame_w / 1280
    if not isinstance(r.box, (list, tuple)) and not hasattr(r.box, "__len__"):
        return []
    out = []
    for q in r.box if r.box is not None else []:
        q = np.asarray(q, float) * s
        out.append((q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()))
    return out


# ---- disegno ---------------------------------------------------------------------------------------
def draw(frame, sc, t, d, ann, data, tracker=None):
    img = Image.new("RGB", (W, H), BG)
    img.paste(Image.fromarray(cv2.cvtColor(cv2.resize(frame, (VW, VH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)), (VX, VY))
    dr = ImageDraw.Draw(img)
    dr.rectangle([VX - 3, VY - 3, VX + VW + 2, VY + VH + 2], outline=LINE, width=3)
    i = max(0, int(np.searchsorted(d.t.values, t + 1e-6, side="right")) - 1)
    r = d.iloc[i]

    # intestazione
    tag, tcol = ("NEGOZI GIÀ VISTI DI GIORNO", CYAN) if sc.scen == "A" else ("STRADA MAI VISTA", YELLOW)
    tw = dr.textlength(tag, font=font(26, "heavy"))
    dr.rounded_rectangle([VX, 16, VX + tw + 32, 58], radius=10, fill=tcol)
    dr.text((VX + 16, 20), tag, font=font(26, "heavy"), fill=INK)
    dr.text((VX + tw + 52, 12), sc.title, font=_fit(dr, sc.title, VW - tw - 60, 42), fill=WHITE)
    dr.text((VX, 70), f"video {sc.video}   ·   {int(t // 60)}:{t % 60:04.1f}", font=font(26, "medium"), fill=LIGHT)
    dr.text((CX, 14), "GeoVision Explorer", font=font(38, "heavy"), fill=WHITE)
    dr.text((CX, 64), "risultati salvati del test", font=font(26, "medium"), fill=LIGHT)

    # insegne lette (riquadro giallo con bordo nero: si vede su qualunque sfondo)
    boxes = r.box if isinstance(r.mappa, str) else []
    if tracker is not None:
        boxes = tracker.update(frame, i, boxes)
    for q in boxes:
        p = [(min(max(VX + x * VW / 1280, VX), VX + VW), min(max(VY + y * VW / 1280, VY), VY + VH)) for x, y in q]
        _outline_poly(dr, p, YELLOW, 6)

    x, w = CX + PAD, CW - 2 * PAD
    # 1. database di foto
    _card(dr, 112, 300, CYAN, "1  DATABASE DI FOTO")
    dr.text((x, 176), "somiglia di più a", font=font(26, "medium"), fill=LIGHT)
    dr.text((x, 208), r.nome_db, font=_fit(dr, r.nome_db, w, 44), fill=WHITE if r.accettato else LIGHT)
    dr.text((x, 270), f"sicurezza {r.p_known:.2f}".replace(".", ","), font=font(30, "heavy"), fill=WHITE)
    th = f"soglia {data.thr:.2f}".replace(".", ",")
    dr.text((x + w - dr.textlength(th, font=font(26, "bold")), 273), th, font=font(26, "bold"), fill=LIGHT)
    by = 316
    dr.rounded_rectangle([x, by, x + w, by + 22], radius=11, fill=(60, 66, 84))
    if r.p_known > 0.03:
        dr.rounded_rectangle([x, by, x + w * r.p_known, by + 22], radius=11, fill=CYAN if r.accettato else (150, 158, 176))
    dr.rectangle([x + w * data.thr - 3, by - 10, x + w * data.thr + 3, by + 32], fill=WHITE)
    msg, c = ("SÌ: abbastanza sicuro", GREEN) if r.accettato else ("NO: non abbastanza sicuro", LIGHT)
    dr.text((x, 352), msg, font=font(30, "heavy"), fill=c)

    # 2. controllo GPS
    gcol = GREEN if r.valido else (RED if r.accettato else LIGHT)
    _card(dr, 428, 170, gcol, "2  CONTROLLO GPS")
    if r.accettato and not np.isnan(r.dist):
        dr.text((x, 490), f"il negozio è a circa {r.dist:.0f} m", font=font(28, "medium"), fill=WHITE)
        dr.text((x, 532), "OK: vicino, va bene" if r.valido else "NO: troppo lontano, scartato", font=font(32, "heavy"), fill=gcol)
    else:
        dr.text((x, 510), "niente da controllare", font=font(30, "medium"), fill=LIGHT)

    # 3. insegna e mappa
    _card(dr, 614, 296, YELLOW, "3  INSEGNA E MAPPA")
    dr.text((x, 678), "parole lette", font=font(26, "medium"), fill=LIGHT)
    words = " · ".join(z.strip() for z in str(r.letto).split("|") if z.strip()) if isinstance(r.letto, str) else ""
    for n, line in enumerate(gd._wrap(dr, words or "nessuna", font(28, "bold"), w, 2)):
        dr.text((x, 710 + 36 * n), line, font=font(28, "bold"), fill=WHITE if words else LIGHT)
    if isinstance(r.mappa, str):
        dr.text((x, 796), "sulla mappa c'è", font=font(26, "medium"), fill=LIGHT)
        dr.text((x, 828), r.mappa, font=_fit(dr, r.mappa, w, 44), fill=YELLOW)
    else:
        dr.text((x, 830), "nessun nome trovato", font=font(30, "bold"), fill=LIGHT)

    # annuncio a voce
    ay, ah, aw = 852, 210, 780
    past = ann[ann.t <= t + 1e-6]
    if len(past):
        a = past.iloc[-1]; col = COL[a.fonte]; fresh = t - a.t < 2.5
        dr.rounded_rectangle([VX, ay, VX + aw, ay + ah], radius=22, fill=col if fresh else CARD, outline=col, width=5)
        fg = INK if fresh else WHITE
        dr.text((VX + 30, ay + 14), "IL SISTEMA DICE", font=font(26, "heavy"), fill=fg if fresh else col)
        gd._speaker(dr, VX + 30, ay + 74, fg if fresh else col)
        dr.text((VX + 112, ay + 52), a.nome, font=_fit(dr, a.nome, aw - 140, 76), fill=fg)
        dr.text((VX + 114, ay + 150), SRC[a.fonte], font=font(30, "heavy"), fill=fg if fresh else col)
    else:
        dr.rounded_rectangle([VX, ay, VX + aw, ay + ah], radius=22, fill=CARD, outline=LINE, width=3)
        dr.text((VX + 30, ay + 14), "IL SISTEMA DICE", font=font(26, "heavy"), fill=LIGHT)
        dr.text((VX + 30, ay + 82), "… niente (sta zitto)", font=font(44, "bold"), fill=LIGHT)

    # nota scritta da noi
    nx, nw = VX + aw + 24, CX - 24 - (VX + aw + 24)
    dr.rounded_rectangle([nx, ay, nx + nw, ay + ah], radius=22, fill=CARD, outline=VIOLET, width=3)
    dr.text((nx + 24, ay + 14), "NOTA (scritta da noi)", font=font(26, "heavy"), fill=VIOLET)
    for n, line in enumerate(gd._wrap(dr, sc.note, font(28, "bold"), nw - 48, 4)):
        dr.text((nx + 24, ay + 54 + 36 * n), line, font=font(28, "bold"), fill=WHITE)
    # piè di pagina sotto la colonna
    dr.text((CX, 938), "Ciano = foto  ·  Giallo = insegna", font=font(26, "bold"), fill=LIGHT)
    dr.text((CX, 976), "Verde = controllo superato", font=font(26, "bold"), fill=LIGHT)
    dr.text((CX, 1014), "Volti e targhe sfocati", font=font(26, "bold"), fill=LIGHT)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def card(title, lines):
    img = Image.new("RGB", (W, H), BG); dr = ImageDraw.Draw(img)
    y = 540 - (150 + 74 * len(lines)) // 2
    dr.text((160, y), title, font=_fit(dr, title, W - 320, 96), fill=WHITE)
    dr.rectangle([164, y + 118, 164 + 220, y + 126], fill=CYAN)
    for n, (text, c) in enumerate(lines):
        dr.text((164, y + 160 + 74 * n), text, font=font(46, "bold"), fill=c)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


OPENING = ("GeoVision Explorer", [("Dice a voce davanti a quale negozio ti trovi.", WHITE),
                                   ("CIANO: riconosciuto dalle foto del database", CYAN),
                                   ("GIALLO: insegna letta e trovata sulla mappa", YELLOW),
                                   ("Volti e targhe sono sfocati per la privacy.", LIGHT)], 6.0)
MIDDLE = ("E se la strada non l'ha mai vista?", [("Togliamo dal database tutti i negozi di Piazza Bologna.", WHITE),
                                                 ("Restano solo la lettura dell'insegna e la mappa.", YELLOW)], 4.5)
CLOSING = ("Risultati del test", [("Negozi già visti di giorno: 9 riconosciuti su 10, di sera", WHITE),
                                  ("Strada mai vista: 4 apparizioni su 12 di negozi in mappa", WHITE),
                                  ("Nomi sbagliati: 0", GREEN),
                                  ("Le scene della demo sono scelte da noi; i numeri sono su tutti i video.", VIOLET)], 7.0)


# ---- anteprime dai fotogrammi salvati ogni 0,5 s ----------------------------------------------------
FRAMES = ROOT / "results/open_world/frames"


def saved_frame(video, t):
    files = list((FRAMES / video).glob(f"{video}_t*.jpg"))
    times = np.array([float(re.search(r"_t([\d.]+)s", f.name).group(1)) for f in files])
    k = int(np.argmin(np.abs(times - t)))
    return times[k], cv2.imread(str(files[k]))


def preview(at, detector=None, tag=""):
    data = gd.Saved(); OUT.mkdir(parents=True, exist_ok=True); paths = []
    for k, t in at:
        sc = gd.SCENES[k]; tt, fr = saved_frame(sc.video, t)
        d, ann = data.table(sc.scen, sc.video), data.announcements(sc)
        if detector is not None:
            i = max(0, int(np.searchsorted(d.t.values, tt + 1e-6, side="right")) - 1)
            fr = blur_regions(fr, detector(fr), sign_boxes(d.iloc[i], fr.shape[1]))
        p = OUT / f"lim_{tag}{k}_{tt:g}.jpg"; cv2.imwrite(str(p), draw(fr, sc, tt, d, ann, data)); paths.append(p)
    for name, c in (("apertura", OPENING), ("chiusura", CLOSING)):
        p = OUT / f"lim_{name}.jpg"; cv2.imwrite(str(p), card(*c[:2])); paths.append(p)
    return paths


# ---- video intero ----------------------------------------------------------------------------------
class PrivateDraw:
    """draw() con prima la sfocatura. Il rilevatore gira su 1280 px; i riquadri restano per qualche fotogramma."""
    def __init__(self):
        import geovision_privacy as gp
        self.P, self.gp, self.key, self.smooth = gp.Privacy(), gp, None, None

    def regions(self, frame, signs):
        s = frame.shape[1] / 1280
        small = cv2.resize(frame, (1280, round(frame.shape[0] / s)), interpolation=cv2.INTER_AREA)
        return [tuple(v * s for v in b[:4]) for b in self.P.regions(small, [tuple(v / s for v in q) for q in signs])]

    def __call__(self, frame, sc, t, d, ann, data, tracker=None):
        if self.key != (sc.video, sc.start):
            self.key, self.smooth = (sc.video, sc.start), self.gp.Smoother(keep=4)
        i = max(0, int(np.searchsorted(d.t.values, t + 1e-6, side="right")) - 1)
        signs = sign_boxes(d.iloc[i], frame.shape[1])
        frame = blur_regions(frame, self.smooth(self.regions(frame, signs)))
        return draw(frame, sc, t, d, ann, data, tracker)


def build(out=OUT / "demo_geovision_lim.mp4"):
    """Stessa demo (stesse scene, stessa voce), con grafica per la LIM e sfocatura."""
    missing = [s.video for s in gd.SCENES if not (gd.pb.SRC / f"{s.video}.MOV").exists()]
    assert not missing, f"mancano i video originali in {gd.pb.SRC}: {sorted(set(missing))}"
    gd.draw, gd.card = PrivateDraw(), card
    gd.OPENING, gd.MIDDLE, gd.CLOSING = OPENING, MIDDLE, CLOSING
    return gd.build(out=out)


if __name__ == "__main__":
    if sys.argv[1:] == ["anteprima"]:
        pd_ = PrivateDraw()
        for p in preview([(3, 8.0), (5, 110.0), (6, 130.0), (8, 173.5), (9, 211.0)],
                         detector=lambda fr: pd_.regions(fr, [])):
            print(p)
    else:
        build()
