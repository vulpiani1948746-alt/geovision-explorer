"""GeoVision Explorer - demo finale: video con voce del sistema ibrido congelato (notebook 10).

NON riesegue il test: rilegge l'esito salvato (results/phase4/esito.pkl) e lo disegna sopra i video.
Ogni scritta usa solo quello che il sistema sapeva fino a quell'istante. Le "note" in basso a destra sono
invece commenti scritti da noi per chi guarda: non sono uscite del sistema.

  python geovision_demo.py             crea results/demo_finale/demo_geovision.mp4
  python geovision_demo.py anteprima   salva solo alcune immagini di controllo
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import geovision_hybrid as hy
import geovision_openworld as ow
import geovision_sealed as gs4
import prepare_piazza_bologna as pb
from demo_live import font

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/demo_finale"
SYSTEM = "IBRIDO CONGELATO"
W, H, FPS, SR = 1920, 1080, 30, 22050
VX, VY, VW, VH = 32, 100, 1376, 774                  # riquadro del video
CX, CW = 1432, 456                                   # colonna di destra
BG, CARD, WHITE, SOFT = (13, 16, 23), (27, 32, 43), (255, 255, 255), (176, 184, 198)
BLUE, ORANGE, GREEN, RED = (92, 170, 255), (255, 176, 58), (88, 208, 134), (255, 112, 112)
COL = {"database": BLUE, "mappa": ORANGE}
SRC = {"database": "riconosciuto dalle foto", "mappa": "insegna letta + mappa"}


@dataclass
class Scene:
    scen: str                 # "A" = negozi già visti di giorno, "B" = strada mai vista
    video: str
    start: float
    end: float
    title: str
    note: str
    hold: float = 0.0         # secondi di fermo immagine alla fine (per far finire la voce)


SCENES = [
    Scene("A", "IMG_6962", 0, 7.5, "Di sera, negozio già visto di giorno", "Caso facile: lo riconosce dalle foto scattate di giorno."),
    Scene("A", "IMG_6963", 0, 6.5, "Due negozi vicini, due metodi diversi", "Sushi Lab lo trova solo la mappa, La Piadineria il database: insieme li prendono entrambi."),
    Scene("A", "IMG_6961", 15.5, 22.8, "Il controllo GPS evita un errore", "Il database crede di vedere Stendal Bar, ma è troppo lontano: scartato. Poi arriva Colette.", 2.0),
    Scene("A", "IMG_7003", 4, 11.5, "Una passeggiata di sera", "L'OCR non riesce a leggere l'insegna, ma le foto bastano."),
    Scene("A", "IMG_7003", 81, 87, "Una passeggiata di sera", "Qui l'OCR legge il nome solo a pezzi."),
    Scene("A", "IMG_7003", 107, 120, "Tre negozi uno dopo l'altro", "Tre locali che non sono su OpenStreetMap: li può dire solo il database."),
    Scene("A", "IMG_7003", 127, 132, "Quando non è sicuro, tace", "È davvero Lino, ma la sicurezza resta sotto la soglia: non dice niente. È un negozio mancato."),
    Scene("B", "IMG_0005", 61.5, 68.5, "Strada mai vista: solo insegna e mappa", "Adesso nel database non c'è nessun negozio di questa zona."),
    Scene("B", "IMG_0005", 170.5, 176.5, "Strada mai vista: solo insegna e mappa", "Un negozio che non avevamo nemmeno annotato: è davvero lì."),
    Scene("B", "IMG_0005", 209, 214, "Strada mai vista: solo insegna e mappa", "Basta leggere un pezzo del nome, se il negozio è sulla mappa lì vicino."),
]


# ---- dati salvati ----------------------------------------------------------------------------------
class Saved:
    def __init__(self):
        self.R = pickle.loads(gs4.RESULT.read_bytes())
        self.names = pd.read_csv(gs4.NAMES).set_index("poi_id").name.to_dict()
        import json
        self.thr = json.loads((ROOT / "results/advanced_demo/models/manifest.json").read_text())["openset"]["threshold"]
        self._c = {}

    def table(self, scen, video) -> pd.DataFrame:
        """Una riga per fotogramma analizzato: cosa dicono i due rami e il controllo GPS."""
        if (scen, video) not in self._c:
            C, M, LOC = self.R["database"][(scen, video)], self.R["mappa"][video], self.R["posizioni"]
            pos = gs4.position_fn(video, C.t.iloc[-1])
            d = C[["t", "poi_scelto", "p_known", "accettato"]].copy()
            d["nome_db"] = d.poi_scelto.map(self.names)
            d["dist"] = [ow.distance_m(*pos(t), *LOC[p]) if p in LOC else np.nan for t, p in zip(d.t, d.poi_scelto)]
            d["valido"] = gs4.geo_check(C, pos, LOC).accettato.values
            d["mappa"], d["letto"], d["box"] = M.pred.values, M.letto.values, M["_boxes"].values
            self._c[(scen, video)] = d
        return self._c[(scen, video)]

    def announcements(self, sc: Scene) -> pd.DataFrame:
        a = self.R["esiti"][sc.scen][2]
        return a[(a.sistema == SYSTEM) & (a.video == sc.video) & (a.t >= sc.start) & (a.t <= sc.end)]


# ---- disegno ---------------------------------------------------------------------------------------
def _wrap(dr, text, f, width, lines):
    out, cur = [], ""
    for w in text.split():
        if dr.textlength((cur + " " + w).strip(), font=f) <= width:
            cur = (cur + " " + w).strip()
        else:
            out.append(cur); cur = w
    out = [x for x in out + [cur] if x]
    if len(out) > lines:
        out = out[:lines]; out[-1] = out[-1][:-1] + "…"
    return out


def _fit(dr, text, width, size, weight="heavy"):
    while size > 20 and dr.textlength(text, font=font(size, weight)) > width:
        size -= 2
    return font(size, weight)


def _card(dr, y, h, color, title):
    dr.rounded_rectangle([CX, y, CX + CW, y + h], radius=18, fill=CARD)
    dr.rounded_rectangle([CX, y, CX + 8, y + h], radius=4, fill=color)
    dr.text((CX + 28, y + 16), title, font=font(24, "bold"), fill=color)


def _speaker(dr, x, y, color):
    dr.polygon([(x, y + 18), (x + 14, y + 18), (x + 32, y + 2), (x + 32, y + 58), (x + 14, y + 42), (x, y + 42)], fill=color)
    for r in (14, 26):
        dr.arc([x + 34 - r, y + 30 - r, x + 34 + r, y + 30 + r], -50, 50, fill=color, width=5)


class BoxTracker:
    """Fa seguire l'insegna al riquadro tra un'analisi e la successiva (optical flow di Lucas-Kanade).
    Serve SOLO al disegno: non cambia né riconoscimenti né annunci."""
    def __init__(self):
        self.i, self.boxes, self.prev, self.pts = None, [], None, None

    def update(self, frame, i, boxes):
        g = cv2.cvtColor(cv2.resize(frame, (1280, 720), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        if i != self.i:                                                        # nuova analisi: si riparte da lì
            self.i, self.boxes = i, [np.float32(q) for q in boxes]
            self.pts = []
            for q in self.boxes:
                m = np.zeros_like(g); cv2.fillPoly(m, [q.astype(np.int32)], 255)
                self.pts.append(cv2.goodFeaturesToTrack(g, 60, 0.01, 4, mask=m))
        else:
            for k, p in enumerate(self.pts):
                if p is None or len(p) < 4:
                    continue
                new, ok, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p, None, winSize=(31, 31), maxLevel=4)
                ok = ok.ravel() == 1
                if ok.sum() >= 4:
                    M, _ = cv2.estimateAffinePartial2D(p[ok], new[ok], method=cv2.RANSAC, ransacReprojThreshold=3)
                    if M is not None:
                        self.boxes[k] = cv2.transform(self.boxes[k][None], M)[0].astype(np.float32)
                self.pts[k] = new[ok]
        self.prev = g
        return self.boxes


def draw(frame, sc: Scene, t, d, ann, data: Saved, tracker=None):
    img = Image.new("RGB", (W, H), BG)
    img.paste(Image.fromarray(cv2.cvtColor(cv2.resize(frame, (VW, VH), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)), (VX, VY))
    dr = ImageDraw.Draw(img)
    i = max(0, int(np.searchsorted(d.t.values, t + 1e-6, side="right")) - 1)      # ultimo fotogramma analizzato
    r = d.iloc[i]
    # intestazione
    dr.text((VX, 14), sc.title, font=font(40, "heavy"), fill=WHITE)
    tag = "NEGOZI GIÀ VISTI DI GIORNO" if sc.scen == "A" else "STRADA MAI VISTA"
    dr.text((VX, 64), f"{tag}   ·   {sc.video}   ·   {int(t // 60)}:{t % 60:04.1f}", font=font(22, "medium"), fill=SOFT)
    dr.text((CX, 24), "GeoVision Explorer", font=font(30, "heavy"), fill=WHITE)
    dr.text((CX, 64), "risultati salvati del test, 14/12/2026", font=font(22, "medium"), fill=SOFT)
    # insegne lette dalla mappa
    boxes = r.box if isinstance(r.mappa, str) else []
    if tracker is not None:
        boxes = tracker.update(frame, i, boxes)
    for q in boxes:
        p = [(min(max(VX + x * VW / 1280, VX), VX + VW), min(max(VY + y * VW / 1280, VY), VY + VH)) for x, y in q]
        dr.line(p + [p[0]], fill=ORANGE, width=5, joint="curve")
    x, w = CX + 28, CW - 52
    # 1. database
    _card(dr, 100, 290, BLUE, "1 · DATABASE DI FOTO")
    dr.text((x, 152), "somiglia di più a", font=font(22, "medium"), fill=SOFT)
    dr.text((x, 182), r.nome_db, font=_fit(dr, r.nome_db, w, 36), fill=WHITE if r.accettato else SOFT)
    dr.text((x, 244), f"sicurezza {r.p_known:.2f}".replace(".", ","), font=font(24, "bold"), fill=WHITE)
    th = f"soglia {data.thr:.2f}".replace(".", ",")
    dr.text((x + w - dr.textlength(th, font=font(22, "medium")), 246), th, font=font(22, "medium"), fill=SOFT)
    dr.rounded_rectangle([x, 286, x + w, 304], radius=9, fill=(58, 65, 80))
    if r.p_known > 0.03:
        dr.rounded_rectangle([x, 286, x + w * r.p_known, 304], radius=9, fill=BLUE if r.accettato else (120, 128, 144))
    dr.rectangle([x + w * data.thr - 2, 278, x + w * data.thr + 2, 312], fill=WHITE)
    msg, c = ("abbastanza sicuro", GREEN) if r.accettato else ("non abbastanza sicuro", SOFT)
    dr.text((x, 330), msg, font=font(26, "bold"), fill=c)
    # 2. GPS
    _card(dr, 406, 164, GREEN if r.valido else (RED if r.accettato else SOFT), "2 · CONTROLLO GPS")
    if r.accettato and not np.isnan(r.dist):
        dr.text((x, 456), f"il negozio è a circa {r.dist:.0f} m", font=font(24, "medium"), fill=WHITE)
        dr.text((x, 498), "vicino: va bene" if r.valido else "troppo lontano: scartato", font=font(28, "bold"), fill=GREEN if r.valido else RED)
    else:
        dr.text((x, 468), "niente da controllare", font=font(26, "medium"), fill=SOFT)
    # 3. mappa
    _card(dr, 586, 288, ORANGE, "3 · INSEGNA E MAPPA")
    dr.text((x, 636), "parole lette", font=font(22, "medium"), fill=SOFT)
    words = " · ".join(z.strip() for z in str(r.letto).split("|") if z.strip()) if isinstance(r.letto, str) else ""
    for n, line in enumerate(_wrap(dr, words or "nessuna", font(24, "medium"), w, 3)):
        dr.text((x, 666 + 32 * n), line, font=font(24, "medium"), fill=WHITE if words else SOFT)
    if isinstance(r.mappa, str):
        dr.text((x, 772), "sulla mappa c'è", font=font(22, "medium"), fill=SOFT)
        dr.text((x, 804), r.mappa, font=_fit(dr, r.mappa, w, 36), fill=ORANGE)
    else:
        dr.text((x, 800), "nessun nome trovato", font=font(26, "bold"), fill=SOFT)
    # annuncio
    past = ann[ann.t <= t + 1e-6]
    if len(past):
        a = past.iloc[-1]; col = COL[a.fonte]; fresh = t - a.t < 2.5
        dr.rounded_rectangle([VX, 894, VX + 860, 1050], radius=22, fill=col if fresh else CARD)
        fg = BG if fresh else WHITE
        _speaker(dr, VX + 34, 942, fg if fresh else col)
        dr.text((VX + 124, 908), a.nome, font=_fit(dr, a.nome, 700, 68), fill=fg)
        dr.text((VX + 126, 998), SRC[a.fonte], font=font(28, "bold"), fill=fg if fresh else col)
    else:
        dr.rounded_rectangle([VX, 894, VX + 860, 1050], radius=22, fill=CARD)
        dr.text((VX + 36, 944), "nessun annuncio", font=font(40, "bold"), fill=SOFT)
    nx = VX + 892
    dr.text((nx, 900), "NOTA PER CHI GUARDA", font=font(20, "bold"), fill=SOFT)
    for n, line in enumerate(_wrap(dr, sc.note, font(28, "medium"), W - 32 - nx, 3)):
        dr.text((nx, 930 + 38 * n), line, font=font(28, "medium"), fill=WHITE)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def card(title, lines):
    img = Image.new("RGB", (W, H), BG); dr = ImageDraw.Draw(img)
    y = 540 - (130 + 62 * len(lines)) // 2
    dr.text((180, y), title, font=_fit(dr, title, W - 360, 84), fill=WHITE)
    for n, (text, c) in enumerate(lines):
        dr.text((184, y + 140 + 62 * n), text, font=font(40, "medium"), fill=c)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


OPENING = ("GeoVision Explorer", [("Dice a voce davanti a quale negozio ti trovi.", WHITE),
                                   ("Blu: riconosciuto dalle foto del database", BLUE),
                                   ("Arancione: insegna letta e trovata sulla mappa", ORANGE)], 5.0)
MIDDLE = ("E se la strada non l'ha mai vista?", [("Togliamo dal database tutti i negozi di Piazza Bologna.", WHITE),
                                                 ("Restano solo la lettura dell'insegna e la mappa.", ORANGE)], 4.5)
CLOSING = ("Risultati del test", [("Negozi già visti di giorno: 9 riconosciuti su 10, di sera", WHITE),
                                  ("Strada mai vista: 4 apparizioni su 12 di negozi in mappa", WHITE),
                                  ("Nomi sbagliati: 0", GREEN),
                                  ("Le scene di questa demo sono scelte da noi; i numeri sono su tutti i video.", SOFT)], 7.0)


# ---- video, voce, unione ------------------------------------------------------------------------------
def read_frames(path, start, end):
    """Fotogrammi a FPS costanti tra start e end: (tempo nel video, immagine)."""
    cap = cv2.VideoCapture(str(path)); src = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, round(start * src)); i = round(start * src); want = start
    while want < end and cap.grab():
        if i / src >= want - 1e-6:
            ok, fr = cap.retrieve()
            if not ok:
                break
            yield i / src, fr
            want += 1 / FPS
        i += 1
    cap.release()


def voice(text, tmp: Path) -> np.ndarray:
    f = ow.speak_to_file(text, tmp / "v.wav")
    if f is None:
        return np.zeros(0, np.int16)
    with wave.open(str(f)) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        return np.frombuffer(w.readframes(w.getnframes()), np.int16)


SWIFT = """
import AVFoundation
let a = CommandLine.arguments
let v = AVURLAsset(url: URL(fileURLWithPath: a[1])), s = AVURLAsset(url: URL(fileURLWithPath: a[2]))
let c = AVMutableComposition()
for (asset, kind) in [(v, AVMediaType.video), (s, AVMediaType.audio)] {
    let src = try await asset.loadTracks(withMediaType: kind)[0]
    let dst = c.addMutableTrack(withMediaType: kind, preferredTrackID: kCMPersistentTrackID_Invalid)!
    let len = min(try await asset.load(.duration), try await v.load(.duration))
    try dst.insertTimeRange(CMTimeRange(start: .zero, duration: len), of: src, at: .zero)
}
let e = AVAssetExportSession(asset: c, presetName: AVAssetExportPreset1920x1080)!
e.fileLengthLimit = 90_000_000                 // circa 90 MB: si manda facilmente
try await e.export(to: URL(fileURLWithPath: a[3]), as: .mp4)
"""


def mux(video: Path, samples: np.ndarray, out: Path, tmp: Path):
    """Unisce immagini e voce con gli strumenti di macOS (niente ffmpeg da installare)."""
    with wave.open(str(tmp / "a.wav"), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(samples.tobytes())
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", str(tmp / "a.wav"), str(tmp / "a.m4a")], check=True)
    (tmp / "main.swift").write_text(SWIFT)
    part = tmp / "out.mp4"
    sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")       # quello adatto al compilatore installato
    env = {**os.environ, **({"SDKROOT": str(sdk)} if sdk.exists() else {})}
    subprocess.run(["xcrun", "swift", str(tmp / "main.swift"), str(video), str(tmp / "a.m4a"), str(part)], check=True, env=env)
    out.write_bytes(part.read_bytes())


def build(scenes=SCENES, out=OUT / "demo_geovision.mp4", cards=True) -> pd.DataFrame:
    data = Saved(); out.parent.mkdir(parents=True, exist_ok=True); rows, speech, n = [], [], 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        wr = cv2.VideoWriter(str(tmp / "v.mp4"), cv2.VideoWriter_fourcc(*"avc1"), FPS, (W, H))
        assert wr.isOpened(), "codec avc1 non disponibile"

        def still(img, sec):
            nonlocal n
            for _ in range(round(sec * FPS)):
                wr.write(img); n += 1
        if cards:
            still(card(*OPENING[:2]), OPENING[2])
        prev = None
        for sc in scenes:
            if cards and sc.scen == "B" and prev == "A":
                still(card(*MIDDLE[:2]), MIDDLE[2])
            prev = sc.scen
            d, ann, t0, img, said = data.table(sc.scen, sc.video), data.announcements(sc), n / FPS, None, set()
            tracker = BoxTracker()
            for t, fr in read_frames(pb.SRC / f"{sc.video}.MOV", sc.start, sc.end):
                for a in ann[ann.t <= t + 1e-6].itertuples():
                    if a.Index not in said:
                        said.add(a.Index); speech.append((n / FPS, f"Davanti a te: {a.nome}"))
                img = draw(fr, sc, t, d, ann, data, tracker); wr.write(img); n += 1
            still(img, sc.hold)
            rows.append({"inizio nella demo": f"{int(t0 // 60)}:{t0 % 60:02.0f}", "video": sc.video, "secondi": f"{sc.start:g}–{sc.end:g}",
                         "scenario": sc.scen, "scena": sc.title, "annunci": ", ".join(ann.nome) or "(silenzio)", "detti": len(said)})
            print(rows[-1], flush=True)
        if cards:
            still(card(*CLOSING[:2]), CLOSING[2])
        wr.release()
        audio = np.zeros(round(n / FPS * SR), np.int16); free = 0
        for at, text in speech:                                  # una frase alla volta, mai sovrapposte
            v = voice(text, tmp); i = max(round(at * SR), free); v = v[:max(0, len(audio) - i)]
            audio[i:i + len(v)] = v; free = i + len(v) + SR // 10
            print(f"voce {i / SR:6.2f}s (annuncio {at:6.2f}s, durata {len(v) / SR:.2f}s) {text}", flush=True)
        mux(tmp / "v.mp4", audio, out, tmp)
    tab = pd.DataFrame(rows); tab.to_csv(out.with_suffix(".csv"), index=False)
    return tab


def preview(at):
    data = Saved(); OUT.mkdir(parents=True, exist_ok=True)
    for k, t in at:
        sc = SCENES[k]; tt, fr = next(read_frames(pb.SRC / f"{sc.video}.MOV", t, t + 1))
        cv2.imwrite(str(OUT / f"anteprima_{k}_{t:g}.jpg"), draw(fr, sc, tt, data.table(sc.scen, sc.video), data.announcements(sc), data))


if __name__ == "__main__":
    if sys.argv[1:] == ["anteprima"]:
        preview([(1, 1.2), (2, 17.7), (6, 130.2), (8, 173.6)])
    else:
        build()
