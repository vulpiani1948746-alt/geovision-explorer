"""Test sigillato (Piazza Bologna): materiale per l'annotazione a mano.

Crea, SENZA far girare nessun riconoscimento:
  results/phase4/provini/IMG_xxxx_pN.jpg   fogli con un fotogramma al secondo e il tempo scritto sopra
  annotations/piazza_bologna_gt.csv        bozza: per ogni video i locali OpenStreetMap entro 100 m dal GPS
                                           (solo distanza, NON quello che dice il sistema) + righe vuote
Il CSV non viene mai sovrascritto se esiste già (contiene il lavoro fatto a mano).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import geovision_openworld as ow

ROOT = Path(__file__).resolve().parent
VIDEOS = {"IMG_6957": "giorno", "IMG_6958": "giorno", "IMG_6961": "sera", "IMG_6962": "sera", "IMG_6963": "sera"}
SRC = ROOT / "data/new_streets"
SHEETS = ROOT / "results/phase4/provini"
GT = ROOT / "annotations/piazza_bologna_gt.csv"
RADIUS_M, BLANK_ROWS = 100, 6
# secondo giro (12-13/12/2026): gli stessi tratti all'ora opposta, più lunghi -> un foglio ogni 2 s.
# Sigillati come gli altri: non fanno parte dei gruppi di sviluppo di geovision_signs.py.
NEW = {"IMG_0005": "giorno", "IMG_7003": "sera"}
GT2 = ROOT / "annotations/piazza_bologna_gt_2.csv"


def sheets(video: str, every_s: int = 1, cols: int = 3, rows: int = 3, width: int = 760):
    frames = ow.extract_frames(SRC / f"{video}.MOV")[::round(every_s / 0.5)]       # estratti ogni 0,5 s
    SHEETS.mkdir(parents=True, exist_ok=True)
    out = []
    for k in range(0, len(frames), cols * rows):
        tiles = []
        for f in frames[k:k + cols * rows]:
            im = cv2.imread(str(f)); im = cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])))
            for col, th in [((0, 0, 0), 8), ((255, 255, 255), 3)]:
                cv2.putText(im, f"{ow.time_of(f):.1f} s", (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, col, th)
            tiles.append(im)
        tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
        p = SHEETS / f"{video}_p{k // (cols * rows) + 1}.jpg"
        cv2.imwrite(str(p), np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        out.append(p)
    return out, len(frames)


def draft() -> pd.DataFrame:
    pos = {v: ow.read_video_gps(SRC / f"{v}.MOV") for v in VIDEOS}
    osm = ow.osm_pois([(p["lat"], p["lon"]) for p in pos.values()], radius_m=250)
    rows = []
    for v, when in VIDEOS.items():
        c = ow.with_distance(osm, pos[v]["lat"], pos[v]["lon"])
        base = {"video": v, "momento": when}
        for r in c[c.dist_m <= RADIUS_M].itertuples():
            rows.append({**base, "negozio": r.name, "in_mappa": "si", "distanza_m": round(r.dist_m)})
        rows += [{**base, "in_mappa": "no"} for _ in range(BLANK_ROWS)]
    return pd.DataFrame(rows, columns=["video", "momento", "negozio", "in_mappa", "distanza_m",
                                       "si_vede", "da_secondo", "a_secondo", "note"])


def draft_new(blank: int = 15) -> pd.DataFrame:
    """Elenco corto: i negozi già annotati a mano nell'altro momento della giornata + righe vuote."""
    g = pd.read_csv(GT); g = g[g.si_vede == "si"]
    rows = []
    for v, when in NEW.items():
        rows += [{"video": v, "momento": when, "negozio": n} for n in g[g.momento != when].negozio.unique()]
        rows += [{"video": v, "momento": when}] * blank
    return pd.DataFrame(rows, columns=["video", "momento", "negozio", "si_vede", "da_secondo", "a_secondo", "note"])


if __name__ == "__main__":
    todo = [(v, 1) for v in VIDEOS] + [(v, 2) for v in NEW]
    for v, every in todo:
        if list(SHEETS.glob(f"{v}_p*.jpg")):
            continue
        s, n = sheets(v, every_s=every)
        print(v, n, "fotogrammi ->", len(s), "fogli", flush=True)
    for path, make in [(GT, draft), (GT2, draft_new)]:
        if path.exists():
            print("esiste già, non lo tocco:", path.name)
        else:
            make().to_csv(path, index=False); print("creato:", path.name)
