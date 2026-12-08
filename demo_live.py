"""GeoVision Explorer — demo "stile YOLO": riquadri sui locali che seguono il video.

A differenza di demo_video.py (un'etichetta fissa per tutto il video), qui ogni locale
riconosciuto riceve un RIQUADRO nella zona dell'immagine in cui si trova, con nome, prove e
affidabilità. Mentre cammini i riquadri compaiono, si spostano e spariscono.

Due fasi:
  1. ANALISI (lenta, una volta per video, salvata in results/demo_cache/<video>.json)
     Un fotogramma ogni --every secondi passa per la pipeline del progetto:
       - CLIP "centered" sul database foto + frame di giorno (notebook, sez. 10) -> shortlist
       - OCR (EasyOCR) -> parole delle insegne, con la loro POSIZIONE nell'immagine
       - SIFT + RANSAC contro i riferimenti dei candidati (notebook, sez. 12) -> inlier,
         con la POSIZIONE dei punti nell'immagine
       - fusione a pesi fissi alpha = 0.1 (fusion_fixed.py)
     Un locale riceve un riquadro solo se ha una prova LOCALIZZATA:
       insegna letta (OCR) e/o almeno --min-inliers corrispondenze geometriche.
       Riquadro = zona delle parole lette ∪ zona dei punti inlier.
  2. RENDERING (veloce, si può rifare cambiando solo la grafica)
     Tracking per locale: un riquadro compare dopo 2 conferme su 3 fotogrammi analizzati
     (1 se ci sono almeno 30 inlier), resta se manca per un solo campione, si muove in modo fluido
     tra un campione e l'altro e svanisce quando il locale esce dall'inquadratura.

Uso:
  python demo_live.py --video data/rome/night1_2026-12-04_raw/IMG_9130.MOV
  python demo_live.py --video data/rome/day1_2026-12-02_raw/IMG_9041.MOV --every 0.25
  python demo_live.py --video ... --render-only      # rifà solo la grafica dalla cache

Onestà della demo: l'analisi è offline (non in tempo reale). Se il video è di giorno, i suoi
fotogrammi vengono tolti dal database prima dell'analisi, per non "barare".
"""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ALPHA_FUSION = 0.1          # scelto di giorno con leave-one-video-out (README)
T_VIS, T_TXT = 0.01, 1.0
K_SHORT, M_REF, LATO = 3, 3, 1024
OCR_SIDE = 1280             # come prepare_rome.py


# --------------------------------------------------------------------------- analisi
def clahe_bgr(bgr, clip=2.0, grid=8):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)
    L = cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(L)
    return cv2.cvtColor(cv2.merge([L, A, B]), cv2.COLOR_LAB2BGR)


def resize_max(img, side):
    h, w = img.shape[:2]
    s = side / max(h, w)
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA), s


class Analyzer:
    def __init__(self, video_stem, reference, day_frames, names_csv, min_inliers):
        import open_clip
        import torch
        from baseline_ocr import load_pois
        from baseline_visual import list_images, pick_device

        self.torch = torch
        self.min_inliers = min_inliers
        self.device = pick_device()
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k")
        self.model = self.model.to(self.device).eval()

        ref = list_images(Path(reference))
        self.pois = sorted({lbl for _, lbl in ref})
        frames = [(p, l) for p, l in list_images(Path(day_frames)) if l in self.pois] \
            if Path(day_frames).exists() else []
        n_before = len(frames)
        frames = [(p, l) for p, l in frames if not p.name.startswith(video_stem + "_")]
        if len(frames) < n_before:
            print(f"Tolti dal database {n_before - len(frames)} fotogrammi dello stesso video.")
        self.db = [(str(p), l) for p, l in ref + frames]
        self.db_y = np.array([l for _, l in self.db])
        self.db_feats = self._db_embeddings()
        self.mu = self.db_feats.mean(0, keepdim=True)
        self.db_c = self._center(self.db_feats)

        self.kw, self.idf = load_pois(names_csv, set(self.pois))
        self.names = {r["poi_id"]: r["name"] for r in csv.DictReader(open(names_csv, encoding="utf-8"))}
        import easyocr
        self.reader = easyocr.Reader(["en", "it"], gpu=self.device != "cpu", verbose=False)
        self.sift = cv2.SIFT_create(nfeatures=2000)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)
        self._ref_feat = {}

    def _center(self, X):
        X = X - self.mu
        return X / X.norm(dim=-1, keepdim=True)

    def _db_embeddings(self):
        from baseline_visual import embed
        cache = Path("data/cache_demo_db.pt")
        paths = [p for p, _ in self.db]
        if cache.exists():
            c = self.torch.load(cache)
            if c["paths"] == paths:
                return c["F"]
        print(f"Calcolo gli embedding del database ({len(paths)} immagini, solo la prima volta)...")
        F = embed(paths, self.model, self.preprocess, self.device).cpu()
        self.torch.save({"paths": paths, "F": F}, cache)
        return F

    def _embed_frame(self, bgr):
        rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        with self.torch.no_grad():
            f = self.model.encode_image(self.preprocess(rgb).unsqueeze(0).to(self.device)).float().cpu()
        return f / f.norm(dim=-1, keepdim=True)

    def _ref_points(self, path):
        if path not in self._ref_feat:
            g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            g, _ = resize_max(g, LATO)
            self._ref_feat[path] = self.sift.detectAndCompute(g, None)
        return self._ref_feat[path]

    def _ref_shop_region(self, path, poi):
        """Zona del locale nella foto di riferimento (coordinate LATO): insegna letta dall'OCR,
        allargata ai lati e verso il basso (la facciata sta sotto l'insegna). None se l'insegna
        non si legge. Salvata in data/cache_demo_refsign.json."""
        if not hasattr(self, "_regions"):
            self._regions_file = Path("data/cache_demo_refsign.json")
            self._regions = json.loads(self._regions_file.read_text()) if self._regions_file.exists() else {}
        if path not in self._regions:
            from baseline_ocr import normalize
            from rapidfuzz import fuzz
            img = cv2.imread(path)
            small, s = resize_max(img, OCR_SIDE)
            g_s = LATO / max(img.shape[:2])
            hits = []
            for b, t, c in self.reader.readtext(small):
                toks = normalize(t)
                if c >= 0.3 and any(fuzz.ratio(w, tok) / 100 >= 0.8 for w in self.kw[poi] for tok in toks):
                    b = np.array(b, dtype=float) / s * g_s
                    hits.append([b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()])
            if hits:
                h = np.array(hits)
                x1, y1, x2, y2 = h[:, 0].min(), h[:, 1].min(), h[:, 2].max(), h[:, 3].max()
                w, hh = x2 - x1, y2 - y1
                self._regions[path] = [x1 - 0.6 * w, y1 - 1.5 * hh, x2 + 0.6 * w, y2 + 6 * hh]
            else:
                self._regions[path] = None
            self._regions_file.write_text(json.dumps(self._regions))
        return self._regions[path]

    def _ransac(self, q_kp, q_desc, ref_path, poi=None):
        """Inlier e posizione nel fotogramma dei soli inlier che cadono sul locale."""
        r_kp, r_desc = self._ref_points(ref_path)
        if q_desc is None or r_desc is None or len(q_desc) < 2 or len(r_desc) < 2:
            return 0, None
        m = [a for a, b in (x for x in self.bf.knnMatch(q_desc, r_desc, k=2) if len(x) == 2)
             if a.distance < 0.75 * b.distance]
        if len(m) < 8:
            return 0, None
        A = np.float32([q_kp[x.queryIdx].pt for x in m])
        B = np.float32([r_kp[x.trainIdx].pt for x in m])
        H, mask = cv2.findHomography(A, B, cv2.RANSAC, 5.0)
        if mask is None:
            return 0, None
        inl = mask.ravel().astype(bool)
        n = int(inl.sum())
        pts = A[inl]
        # per il riquadro servono solo i punti sul locale: lo sfondo comune (palazzi, alberi)
        # combacia anche lui e sposterebbe il riquadro altrove
        reg = self._ref_shop_region(ref_path, poi) if (poi and n >= self.min_inliers) else None
        if reg is not None:
            Bi = B[inl]
            on_shop = (Bi[:, 0] >= reg[0]) & (Bi[:, 0] <= reg[2]) & (Bi[:, 1] >= reg[1]) & (Bi[:, 1] <= reg[3])
            pts = pts[on_shop] if on_shop.sum() >= 6 else None
        return n, pts

    def analyze_frame(self, bgr, night=None):
        from baseline_ocr import normalize, score
        from rapidfuzz import fuzz

        H0, W0 = bgr.shape[:2]
        if night is None:   # stima: di sera molti pixel sono quasi neri
            night = float((cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) < 50).mean()) > 0.3
        dark = night
        work = clahe_bgr(bgr) if dark else bgr

        # 1. CLIP centered -> punteggio per locale
        q = self._center(self._embed_frame(work))
        sims = (q @ self.db_c.T).numpy()[0]
        s_clip = np.array([sims[self.db_y == p].max() for p in self.pois])

        # 2. OCR con posizione delle parole
        small, s_ocr = resize_max(work, OCR_SIDE)
        ocr = [(np.array(b, dtype=float) / s_ocr, t, float(c)) for b, t, c in self.reader.readtext(small)]
        s_txt_d = score([(t, c) for _, t, c in ocr], self.kw, self.idf, 0.8)
        s_txt = np.array([s_txt_d[p] for p in self.pois])
        text_boxes = {p: [] for p in self.pois}
        unmatched = []
        for box, t, c in ocr:
            toks = normalize(t)
            # punteggio della singola scritta per ogni locale (idf: parole rare pesano di più)
            bs = {p: sum(self.idf[w] * max((fuzz.ratio(w, tok) / 100 for tok in toks), default=0)
                         for w in self.kw[p]
                         if any(fuzz.ratio(w, tok) / 100 >= 0.8 for tok in toks))
                  for p in self.pois}
            ranked = sorted(bs, key=bs.get, reverse=True)
            best = bs[ranked[0]]
            # la scritta appartiene a un locale solo se lo indica in modo univoco:
            # "bar" o "gelateria" da soli valgono per più locali e non bastano per un riquadro
            # ...e solo se l'OCR è abbastanza sicuro di quello che ha letto (sotto 0,3 sono
            # quasi sempre scritte storpiate, es. "DoLc s DEQUIA2S")
            if best > 0 and best > bs[ranked[1]] + 1e-6 and c >= 0.3:
                text_boxes[ranked[0]].append((box, t, c))
            elif best == 0 and c >= 0.6 and sum(ch.isalpha() for ch in t) >= 5:
                unmatched.append((box, t, c))

        # 3. fusione a pesi fissi
        def softmax(x):
            e = np.exp(x - x.max())
            return e / e.sum()
        p_fus = ALPHA_FUSION * softmax(s_clip / T_VIS) + (1 - ALPHA_FUSION) * softmax(s_txt / T_TXT)

        # 4. SIFT + RANSAC sui candidati (shortlist CLIP + locali letti dall'OCR)
        gray, s_sift = resize_max(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY), LATO)
        q_kp, q_desc = self.sift.detectAndCompute(gray, None)
        cand = list(np.argsort(-s_clip)[:K_SHORT])
        cand += [self.pois.index(p) for p in self.pois if text_boxes[p] and self.pois.index(p) not in cand]

        dets = []
        for ci in cand:
            p = self.pois[ci]
            idx = np.where(self.db_y == p)[0]
            best_refs = idx[np.argsort(-sims[idx])[:M_REF]]
            inl, pts = 0, None
            for j in best_refs:
                n, pt = self._ransac(q_kp, q_desc, self.db[j][0], p)
                if n > inl:
                    inl, pts = n, pt
            # riquadro: dove è stata letta l'insegna; se non c'è testo, dove combaciano i punti
            # geometrici (solo sopra la soglia RANSAC). I punti si spargono anche sui negozi
            # vicini presenti nella foto di riferimento, quindi con il testo non li usiamo.
            boxes = [[b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()] for b, _, _ in text_boxes[p]]
            if not boxes and inl >= self.min_inliers and pts is not None:
                pts = pts / s_sift
                x1, y1 = np.percentile(pts, 10, axis=0)
                x2, y2 = np.percentile(pts, 90, axis=0)
                boxes.append([x1, y1, x2, y2])
            if not boxes:
                continue
            b = np.array(boxes)
            x1, y1, x2, y2 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
            pw, ph = 0.18 * (x2 - x1) + 8, 0.35 * (y2 - y1) + 8
            box = [max(0, x1 - pw) / W0, max(0, y1 - ph) / H0, min(W0, x2 + pw) / W0, min(H0, y2 + ph) / H0]
            words = [t for _, t, _ in sorted(text_boxes[p], key=lambda x: -x[2])][:2]
            ocr_conf = max([c for _, _, c in text_boxes[p]], default=0.0)
            dets.append({"poi": p, "box": [round(float(v), 4) for v in box], "inliers": inl,
                         "words": words, "ocr_conf": round(ocr_conf, 3),
                         "p_fusion": round(float(p_fus[ci]), 4),
                         "clip_rank": int(np.where(np.argsort(-s_clip) == ci)[0][0]) + 1})

        # insegne lette ma di nessun locale del database: la più grande che non tocca un riquadro noto
        unknown = []

        def overlaps(nb):
            return any(not (nb[2] < d["box"][0] or nb[0] > d["box"][2] or nb[3] < d["box"][1] or nb[1] > d["box"][3])
                       for d in dets)
        cands = []
        for box, t, c in unmatched:
            nb = [float(v) for v in (box[:, 0].min() / W0, box[:, 1].min() / H0, box[:, 0].max() / W0, box[:, 1].max() / H0)]
            if nb[3] - nb[1] > 0.025 and not overlaps(nb):
                cands.append(((nb[3] - nb[1]) * (nb[2] - nb[0]) * c, t, c, nb))
        if cands:
            _, t, c, nb = max(cands)
            unknown.append({"text": t, "conf": round(c, 3), "box": [round(v, 4) for v in nb]})
        top = int(p_fus.argmax())
        return {"dark": dark, "dets": dets, "unknown": unknown,
                "frame_top": {"poi": self.pois[top], "p": round(float(p_fus[top]), 4)}}


def analyze_video(video, every, args):
    cache = Path("results/demo_cache") / f"{video.stem}.json"
    night = {"sera": True, "giorno": False}.get(args.condition)
    if args.condition == "auto" and ("night" in str(video).lower() or "sera" in str(video).lower()):
        night = True
    key = {"every": every, "min_inliers": args.min_inliers, "night": night, "version": 6}
    if cache.exists():
        c = json.loads(cache.read_text())
        if c.get("key") == key:
            print(f"Analisi già presente: {cache}")
            return c
    an = Analyzer(video.stem, args.reference, args.day_frames, args.names, args.min_inliers)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps * every))
    samples = []
    for idx in range(0, n, step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        r = an.analyze_frame(frame, night)
        r["t"] = round(idx / fps, 3)
        samples.append(r)
        found = ", ".join(f"{an.names.get(d['poi'], d['poi'])} ({d['inliers']} pt"
                          f"{', testo' if d['words'] else ''})" for d in r["dets"]) or "-"
        print(f"  t={r['t']:5.1f}s  {found}")
    cap.release()
    out = {"key": key, "video": video.name, "fps": fps, "names": an.names, "samples": samples}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


# --------------------------------------------------------------------------- tracking
def strength(d):
    """0-1: quanto è solida la prova localizzata (testo letto e/o geometria)."""
    g = min(1.0, max(0.0, (d["inliers"] - 10) / 40))
    t = 0.45 + 0.5 * d["ocr_conf"] if d["words"] else 0.0
    return 1 - (1 - g) * (1 - t)


def build_tracks(samples):
    """Per ogni locale: in quali campioni è 'acceso' (isteresi) e con quale riquadro smussato."""
    pois = sorted({d["poi"] for s in samples for d in s["dets"]})
    tracks = {}
    for p in pois:
        det = [next((d for d in s["dets"] if d["poi"] == p), None) for s in samples]
        on, active, miss = [], False, 0
        for i, d in enumerate(det):
            recent = sum(x is not None for x in det[max(0, i - 2): i + 1])
            if d is not None:
                miss = 0
                # serve una seconda conferma, a meno di una prova geometrica molto forte
                if not active and (recent >= 2 or d["inliers"] >= 30):
                    active = True
            else:
                miss += 1
                if miss >= 2:
                    active = False
            on.append(active)
        # riquadro smussato (media mobile esponenziale) e tenuto fermo nei buchi brevi
        boxes, last = [], None
        for d in det:
            if d is not None:
                b = np.array(d["box"])
                last = b if last is None else 0.55 * b + 0.45 * last
            boxes.append(None if last is None else last.copy())
        info, last_d = [], None
        for d in det:
            last_d = d or last_d
            info.append(last_d)
        tracks[p] = {"on": on, "box": boxes, "det": info}
    return tracks


# --------------------------------------------------------------------------- grafica
PALETTE = [(255, 196, 0), (0, 200, 255), (255, 95, 120), (120, 230, 120), (190, 140, 255),
           (255, 150, 60), (60, 220, 200), (255, 120, 220), (170, 210, 60), (110, 160, 255)]
FONT_FILES = ["/System/Library/Fonts/Avenir Next.ttc", "/System/Library/Fonts/HelveticaNeue.ttc"]
_fonts = {}


def font(size, weight="bold"):
    key = (size, weight)
    if key not in _fonts:
        idx = {"bold": 2, "medium": 5, "regular": 7, "heavy": 8}[weight]  # Avenir Next
        f = None
        for path in FONT_FILES:
            if Path(path).exists():
                try:
                    f = ImageFont.truetype(path, size, index=idx if "Avenir" in path else 1)
                    break
                except OSError:
                    pass
        _fonts[key] = f or ImageFont.load_default()
    return _fonts[key]


def poi_color(poi, all_pois):
    return PALETTE[all_pois.index(poi) % len(PALETTE)]


def text_on(rgb):
    return (20, 22, 26) if (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) > 150 else (255, 255, 255)


def draw_box(dr, box, color, a, s, dashed=False):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    dr.rectangle(box, fill=color + (int(28 * a),), outline=color + (int(120 * a),), width=max(1, round(1.5 * s)))
    L, t = min(w, h) * 0.22, max(2, round(4 * s))
    if dashed:
        for xa in np.arange(x1, x2, 18 * s):
            dr.line([(xa, y1), (min(xa + 9 * s, x2), y1)], fill=color + (int(230 * a),), width=t // 2 + 1)
            dr.line([(xa, y2), (min(xa + 9 * s, x2), y2)], fill=color + (int(230 * a),), width=t // 2 + 1)
        return
    c = color + (int(255 * a),)
    for (px, py, dx, dy) in [(x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)]:
        dr.line([(px, py), (px + dx * L, py)], fill=c, width=t)
        dr.line([(px, py), (px, py + dy * L)], fill=c, width=t)


def draw_label(dr, box, title, sub, color, a, s, level, W):
    f1, f2 = font(round(26 * s), "bold"), font(round(17 * s), "medium")
    pad = round(10 * s)
    w1 = dr.textlength(title, font=f1)
    w2 = dr.textlength(sub, font=f2) + round(46 * s)
    lw = max(w1, w2) + 2 * pad
    lh = round(26 * s) + round(17 * s) + round(16 * s) + pad
    x = min(max(0, box[0]), W - lw)
    y = box[1] - lh - round(6 * s)
    if y < round(70 * s):                      # niente spazio sopra: etichetta dentro il riquadro,
        y = max(box[1] + round(6 * s), round(70 * s))   # ma sempre sotto la barra del titolo
    dr.rounded_rectangle([x, y, x + lw, y + lh], radius=round(10 * s), fill=color + (int(235 * a),))
    fg = text_on(color) + (int(255 * a),)
    dr.text((x + pad, y + pad * 0.6), title, font=f1, fill=fg)
    yy = y + pad * 0.6 + round(32 * s)
    # affidabilità: 3 tacche
    for k in range(3):
        on = k < level
        bx = x + pad + k * round(11 * s)
        dr.rounded_rectangle([bx, yy + round(4 * s), bx + round(8 * s), yy + round(14 * s)], radius=round(2 * s),
                             fill=fg if on else fg[:3] + (int(70 * a),))
    dr.text((x + pad + round(40 * s), yy), sub, font=f2, fill=fg)


def render(video, analysis, out_path, max_side, preview):
    samples, names = analysis["samples"], analysis["names"]
    times = np.array([s["t"] for s in samples])
    tracks = build_tracks(samples)
    all_pois = sorted(set(names) | set(tracks))
    seen_order = []

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Impossibile leggere il video {video}")
    frame, _ = resize_max(frame, max_side)
    H, W = frame.shape[:2]
    H, W = H // 2 * 2, W // 2 * 2
    s = min(W, H) / 720
    writer = None
    for cc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*cc), fps, (W, H))
        if writer.isOpened():
            break
    bands = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bands)
    top_h, bot_h = round(64 * s), round(92 * s)
    for k in range(top_h):
        bd.line([(0, k), (W, k)], fill=(8, 10, 14, int(200 * (1 - k / top_h) ** 1.2)))
    for k in range(bot_h):
        bd.line([(0, H - 1 - k), (W, H - 1 - k)], fill=(8, 10, 14, int(190 * (1 - k / bot_h) ** 1.2)))
    fade = {p: 0.0 for p in tracks}
    fi = 0
    while ok:
        frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        t = fi / fps
        i = int(np.searchsorted(times, t, side="right") - 1)
        i = max(0, min(i, len(samples) - 1))
        j = min(i + 1, len(samples) - 1)
        u = 0.0 if j == i else float(np.clip((t - times[i]) / (times[j] - times[i]), 0, 1))
        dark = samples[i]["dark"]

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
        # sfumature scure in alto e in basso, sotto a tutto il resto
        img = Image.alpha_composite(img, bands)
        ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov)

        visible = []
        for p, tr in tracks.items():
            target = 1.0 if tr["on"][i] else 0.0
            fade[p] += (target - fade[p]) * min(1.0, 6.0 / fps)   # dissolvenza ~0,3 s
            if fade[p] < 0.04 or tr["box"][i] is None:
                continue
            b = tr["box"][i]
            if tr["on"][j] and tr["box"][j] is not None:
                b = (1 - u) * b + u * tr["box"][j]                # movimento fluido tra i campioni
            visible.append((p, b, fade[p], tr["det"][i]))
            if tr["on"][i] and p not in seen_order:
                seen_order.append(p)

        visible.sort(key=lambda v: (v[1][2] - v[1][0]) * (v[1][3] - v[1][1]), reverse=True)
        # prima tutti i riquadri, poi tutte le etichette: disegnare su uno strato RGBA sostituisce
        # i pixel, quindi un riquadro disegnato dopo cancellerebbe l'etichetta di un altro
        for p, b, a, d in visible:
            draw_box(dr, [b[0] * W, b[1] * H, b[2] * W, b[3] * H], poi_color(p, all_pois), a, s)
        for p, b, a, d in visible:
            col = poi_color(p, all_pois)
            box = [b[0] * W, b[1] * H, b[2] * W, b[3] * H]
            st = strength(d)
            level = 3 if st >= 0.75 else 2 if st >= 0.45 else 1
            parts = []
            if d["words"]:
                parts.append(f"«{d['words'][0].upper()[:16]}»")
            if d["inliers"] >= 15:
                parts.append(f"{d['inliers']} punti combaciano")
            draw_label(dr, box, names.get(p, p), "  ·  ".join(parts) or "aspetto simile", col, a, s, level, W)

        # sconosciuti: mostrati solo se letti in due campioni vicini (niente lampeggi)
        near = [samples[k]["unknown"] for k in (i - 1, i + 1) if 0 <= k < len(samples)]
        if any(near):
            for u_ in samples[i]["unknown"]:
                ub = u_["box"]
                box = [ub[0] * W, ub[1] * H, ub[2] * W, ub[3] * H]
                grey = (200, 205, 212)
                draw_box(dr, box, grey, 0.9, s, dashed=True)
                draw_label(dr, box, "Non in database", f"letto «{u_['text'].upper()[:18]}»", grey, 0.9, s, 0, W)

        # --- barra in alto
        dr.text((round(20 * s), round(14 * s)), "GEOVISION", font=font(round(22 * s), "heavy"), fill=(255, 255, 255, 255))
        gx = round(20 * s) + dr.textlength("GEOVISION ", font=font(round(22 * s), "heavy"))
        dr.text((gx, round(14 * s)), "EXPLORER", font=font(round(22 * s), "regular"), fill=(255, 255, 255, 200))
        blink = 255 if (fi // max(1, int(fps / 2))) % 2 == 0 else 110
        rx = W - round(20 * s)
        tstr = f"{int(t // 60):02d}:{t % 60:04.1f}"
        tw = dr.textlength(tstr, font=font(round(18 * s), "medium"))
        dr.text((rx - tw, round(17 * s)), tstr, font=font(round(18 * s), "medium"), fill=(255, 255, 255, 230))
        mode = "SERA · CONTRASTO+" if dark else "GIORNO"
        mw = dr.textlength(mode, font=font(round(15 * s), "bold")) + round(18 * s)
        mx = rx - tw - round(16 * s) - mw
        dr.rounded_rectangle([mx, round(15 * s), mx + mw, round(41 * s)], radius=round(13 * s), fill=(255, 255, 255, 40))
        dr.text((mx + round(9 * s), round(19 * s)), mode, font=font(round(15 * s), "bold"), fill=(255, 255, 255, 230))
        dr.ellipse([mx - round(22 * s), round(23 * s), mx - round(12 * s), round(33 * s)], fill=(255, 70, 70, blink))

        # --- in basso: locali riconosciuti finora
        if seen_order:
            dr.text((round(20 * s), H - round(78 * s)), "LOCALI RICONOSCIUTI", font=font(round(13 * s), "bold"),
                    fill=(255, 255, 255, 170))
            x = round(20 * s)
            now = {v[0] for v in visible if v[2] > 0.5}
            for p in seen_order:
                lbl = names.get(p, p)
                f = font(round(17 * s), "bold")
                cw = dr.textlength(lbl, font=f) + round(30 * s)
                if x + cw > W - round(20 * s):
                    break
                col = poi_color(p, all_pois)
                y0 = H - round(52 * s)
                if p in now:
                    dr.rounded_rectangle([x, y0, x + cw, y0 + round(32 * s)], radius=round(16 * s), fill=col + (240,))
                    dr.text((x + round(15 * s), y0 + round(5 * s)), lbl, font=f, fill=text_on(col) + (255,))
                else:
                    dr.rounded_rectangle([x, y0, x + cw, y0 + round(32 * s)], radius=round(16 * s),
                                         outline=col + (200,), width=max(1, round(2 * s)))
                    dr.text((x + round(15 * s), y0 + round(5 * s)), lbl, font=f, fill=(255, 255, 255, 220))
                x += cw + round(10 * s)
        else:
            dr.text((round(20 * s), H - round(50 * s)), "Cerco insegne e facciate…", font=font(round(17 * s), "medium"),
                    fill=(255, 255, 255, 190))

        out = cv2.cvtColor(np.array(Image.alpha_composite(img, ov).convert("RGB")), cv2.COLOR_RGB2BGR)
        writer.write(out)
        if preview:
            cv2.imshow("GeoVision Explorer", out)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        ok, frame = cap.read()
        fi += 1
    cap.release()
    writer.release()
    if preview:
        cv2.destroyAllWindows()
    print(f"Demo salvata: {out_path}  ({fi} fotogrammi, {len(samples)} analizzati)")


def main():
    ap = argparse.ArgumentParser(description="Demo GeoVision con riquadri sui locali")
    ap.add_argument("--video", required=True)
    ap.add_argument("--every", type=float, default=0.5, help="secondi tra due fotogrammi analizzati")
    ap.add_argument("--min-inliers", type=int, default=20, help="soglia RANSAC (notebook, sez. 12)")
    ap.add_argument("--reference", default="data/rome_reference")
    ap.add_argument("--day-frames", default="data/rome_test", help="frame di giorno aggiunti al database")
    ap.add_argument("--names", default="annotations/poi_names.csv")
    ap.add_argument("--condition", choices=["auto", "giorno", "sera"], default="auto",
                    help="sera = migliora il contrasto (CLAHE) prima dell'analisi; auto lo capisce "
                         "dal nome della cartella (night) o dalla luminosità")
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--render-only", action="store_true", help="usa solo l'analisi in cache")
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.is_file():
        raise SystemExit(f"Video non trovato: {video}")
    if args.render_only:
        cache = Path("results/demo_cache") / f"{video.stem}.json"
        if not cache.exists():
            raise SystemExit(f"Nessuna analisi in cache per {video.stem}: togli --render-only")
        analysis = json.loads(cache.read_text())
    else:
        analysis = analyze_video(video, args.every, args)
    out = Path(args.out) if args.out else Path("results") / f"demo_live_{video.stem}.mp4"
    render(video, analysis, out, args.max_side, args.preview)


if __name__ == "__main__":
    main()
