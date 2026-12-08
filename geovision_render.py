"""Video annotato per l'analisi di GeoVisionEngine (riusa font, colori e riquadri di demo_live.py).

Cosa si vede in ogni fotogramma del video di uscita (solo informazioni disponibili fino a quell'istante,
cioè come in una vera esecuzione dal vivo):
  * scheda in basso a sinistra: locale riconosciuto (o "Locale sconosciuto"), confidenza lisciata,
    p(noto) dell'open-set, predizione del singolo fotogramma vs predizione lisciata;
  * indizi usati: accordo di CLIP e DINOv2, parole OCR che corrispondono, inlier RANSAC;
  * riquadri: SOLO dove l'OCR ha letto un'insegna attribuibile in modo univoco a un locale
    (localizzazione spaziale), distinti dal riconoscimento globale della scheda;
  * linea del tempo in basso, colorata con la predizione finale di ogni fotogramma analizzato.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from demo_live import PALETTE, draw_box, font, text_on
from geovision_engine import UNKNOWN, UNKNOWN_NAME

GREY = (150, 156, 166)


def _color(poi, order):
    if poi == UNKNOWN:
        return GREY
    if poi not in order:
        order.append(poi)
    return PALETTE[order.index(poi) % len(PALETTE)]


def _chip(dr, x, y, text, ok, s, a=1.0):
    f = font(round(15 * s), "medium")
    pad = round(8 * s)
    w = dr.textlength(text, font=f) + 2 * pad + round(14 * s)
    h = round(26 * s)
    bg = (46, 160, 90) if ok is True else ((70, 74, 82) if ok is None else (150, 60, 60))
    dr.rounded_rectangle([x, y, x + w, y + h], radius=round(13 * s), fill=bg + (int(225 * a),))
    dr.ellipse([x + pad, y + h / 2 - 3 * s, x + pad + 6 * s, y + h / 2 + 3 * s], fill=(255, 255, 255, int(230 * a)))
    dr.text((x + pad + round(13 * s), y + round(4 * s)), text, font=f, fill=(255, 255, 255, int(255 * a)))
    return x + w + round(6 * s)


def render_video(analysis, names: dict, out_path, max_side=1280, show_boxes=True, max_seconds=None):
    fr = analysis.frames.reset_index(drop=True)
    times = fr["t"].values
    cap = cv2.VideoCapture(analysis.video)
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire {analysis.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = max(n_total / fps if n_total else times[-1], times[-1] + 1e-3)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Impossibile leggere {analysis.video}")
    h0, w0 = frame.shape[:2]
    sc = min(1.0, max_side / max(h0, w0))
    W, H = int(w0 * sc) // 2 * 2, int(h0 * sc) // 2 * 2
    s = min(W, H) / 720
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for cc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*cc), fps, (W, H))
        if writer.isOpened():
            break
    if writer is None or not writer.isOpened():
        raise RuntimeError("Nessun codec video disponibile (avc1/mp4v)")

    order = []
    for p in fr["pred_finale"]:
        _color(p, order)
    # sfumature fisse in alto e in basso
    bands = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bands)
    top_h, bot_h = round(70 * s), round(250 * s)
    for k in range(top_h):
        bd.line([(0, k), (W, k)], fill=(8, 10, 14, int(200 * (1 - k / top_h) ** 1.2)))
    for k in range(bot_h):
        bd.line([(0, H - 1 - k), (W, H - 1 - k)], fill=(8, 10, 14, int(215 * (1 - k / bot_h) ** 1.3)))
    # linea del tempo precalcolata
    m = round(24 * s)
    tl_y, tl_h = H - round(22 * s), round(8 * s)
    tl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    td = ImageDraw.Draw(tl)
    td.rounded_rectangle([m, tl_y, W - m, tl_y + tl_h], radius=tl_h // 2, fill=(255, 255, 255, 50))
    every = analysis.meta.get("every", 0.5)
    for i, r in fr.iterrows():
        x1 = m + (W - 2 * m) * r["t"] / duration
        x2 = m + (W - 2 * m) * min(duration, r["t"] + every) / duration
        td.rectangle([x1, tl_y, max(x1 + 1, x2), tl_y + tl_h], fill=_color(r["pred_finale"], order) + (230,))
    bands = Image.alpha_composite(bands, tl)

    fi = 0
    while ok:
        t = fi / fps
        if max_seconds and t > max_seconds:
            break
        frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        img = Image.alpha_composite(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA"), bands)
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)
        i = int(np.searchsorted(times, t, side="right") - 1)      # ultimo fotogramma analizzato (causale)

        # intestazione
        dr.text((m, round(18 * s)), "GEOVISION EXPLORER", font=font(round(22 * s), "heavy"), fill=(255, 255, 255, 255))
        sub = f"CLIP + DINOv2 + OCR + RANSAC · fusione adattiva · N={analysis.meta.get('n_temporal', 5)}"
        dr.text((m, round(44 * s)), sub, font=font(round(13 * s), "medium"), fill=(220, 224, 230, 200))
        clock = f"{int(t // 60):02d}:{t % 60:04.1f}"
        fc = font(round(18 * s), "bold")
        dr.text((W - m - dr.textlength(clock, font=fc), round(20 * s)), clock, font=fc, fill=(255, 255, 255, 255))
        if int(t * 2) % 2 == 0:
            dr.ellipse([W - m - dr.textlength(clock, font=fc) - 18 * s, 27 * s,
                        W - m - dr.textlength(clock, font=fc) - 8 * s, 37 * s], fill=(255, 70, 70, 255))

        if i >= 0:
            r = fr.iloc[i]
            poi = r["pred_finale"]
            col = _color(poi, order)
            # riquadri OCR (localizzazione spaziale), coordinate del fotogramma a 1280 px
            if show_boxes:
                for b in analysis.boxes.get(int(r["i"]), []):
                    f_scale = W / analysis.meta.get("frame_w", W)
                    x1, y1, x2, y2 = [v * f_scale for v in b["box"]]
                    pad = 0.25 * (y2 - y1)
                    bx = (x1 - pad, y1 - pad, x2 + pad, y2 + pad)
                    c2 = _color(b["poi"], order)
                    draw_box(dr, bx, c2, 1.0, s)
                    lab = f"{names.get(b['poi'], b['poi'])} · OCR \"{b['testo']}\""
                    fl = font(round(14 * s), "bold")
                    lw = dr.textlength(lab, font=fl) + round(14 * s)
                    ly = max(round(70 * s), bx[1] - round(26 * s))
                    dr.rounded_rectangle([bx[0], ly, bx[0] + lw, ly + round(22 * s)], radius=round(6 * s),
                                         fill=c2 + (235,))
                    dr.text((bx[0] + round(7 * s), ly + round(3 * s)), lab, font=fl, fill=text_on(c2) + (255,))

            # scheda principale
            cw, ch = min(W - 2 * m, round(560 * s)), round(170 * s)
            x0, y0 = m, tl_y - round(14 * s) - ch
            dr.rounded_rectangle([x0, y0, x0 + cw, y0 + ch], radius=round(16 * s), fill=(14, 16, 22, 200))
            dr.rounded_rectangle([x0, y0, x0 + round(7 * s), y0 + ch], radius=round(4 * s), fill=col + (255,))
            px = x0 + round(22 * s)
            head = "LOCALE SCONOSCIUTO" if poi == UNKNOWN else f"LOCALE RICONOSCIUTO · {poi}"
            dr.text((px, y0 + round(12 * s)), head, font=font(round(13 * s), "bold"), fill=col + (255,))
            title = UNKNOWN_NAME if poi == UNKNOWN else names.get(poi, poi)
            dr.text((px, y0 + round(30 * s)), title, font=font(round(34 * s), "heavy"), fill=(255, 255, 255, 255))
            # barra di confidenza
            by = y0 + round(80 * s)
            bw = cw - round(44 * s) - round(190 * s)
            conf = float(r["conf_liscia"])
            dr.rounded_rectangle([px, by, px + bw, by + round(8 * s)], radius=round(4 * s), fill=(255, 255, 255, 45))
            dr.rounded_rectangle([px, by, px + max(4, bw * conf), by + round(8 * s)], radius=round(4 * s),
                                 fill=col + (255,))
            dr.text((px + bw + round(12 * s), by - round(6 * s)),
                    f"conf {conf:.2f} · p(noto) {r['p_known']:.2f}", font=font(round(14 * s), "medium"),
                    fill=(230, 232, 236, 255))
            # indizi
            cy = y0 + round(100 * s)
            cx = px
            cx = _chip(dr, cx, cy, f"CLIP {r['clip_top']}", r["clip_top"] == r["pred_liscia"], s)
            cx = _chip(dr, cx, cy, f"DINOv2 {r['dino_top']}", r["dino_top"] == r["pred_liscia"], s)
            if r["ocr_match"]:
                cx = _chip(dr, cx, cy, f"OCR \"{r['ocr_match'][:18]}\"", r["ocr_top"] == r["pred_liscia"], s)
            else:
                cx = _chip(dr, cx, cy, "OCR —", None, s)
            _chip(dr, cx, cy, f"RANSAC {int(r['inlier_scelto'])}", r["inlier_scelto"] >= 20 or None, s)
            # fotogramma vs lisciato
            nl = names.get(r["pred_liscia"], r["pred_liscia"])
            line = (f"singolo fotogramma: {names.get(r['pred_frame'], r['pred_frame'])} ({r['conf_frame']:.2f})"
                    f"   ·   media ultimi {analysis.meta.get('n_temporal', 5)}: {nl}")
            if poi == UNKNOWN:
                line = f"più vicino: {nl} · p(noto) {r['p_known']:.2f} sotto la soglia {analysis.meta.get('soglia', 0):.2f}"
            dr.text((px, y0 + round(138 * s)), line, font=font(round(13 * s), "regular"), fill=(205, 210, 218, 255))

        # indicatore sulla linea del tempo
        xh = m + (W - 2 * m) * min(1.0, t / duration)
        dr.rounded_rectangle([xh - 2 * s, tl_y - 5 * s, xh + 2 * s, tl_y + tl_h + 5 * s], radius=round(2 * s),
                             fill=(255, 255, 255, 255))
        img = Image.alpha_composite(img, ov)
        writer.write(cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR))
        ok, frame = cap.read()
        fi += 1
    cap.release()
    writer.release()
    return out_path
