"""Prepara la zona 2 (università) per il test di generalizzazione.

Legge annotations/rome_zone2.csv (segmenti di video con t_start/t_end, più foto) e crea:
  data/zone2_reference/<POI>/  foto di giorno + fotogrammi dei video di GIORNO (database)
  data/zone2_test/<POI>/       fotogrammi dei video di SERA dei locali presenti nel database
  data/zone2_unknown/<ID>/     fotogrammi di SERA di locali assenti dal database (es. P21) o di
                               pubblicità (AD): servono per l'open-set

Righe MULTI, NONE, EXCLUDE: ignorate. Protocollo giorno -> sera, come la zona 1 della serata.
"""
import argparse
import csv
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import cv2

RAW = Path("data/rome/zone2_raw")
PHOTOS = Path("data/rome/zone2_photos_jpg")
EXTRA = Path("data/rome/zone2_extra")
SKIP = {"MULTI", "NONE", "EXCLUDE", "UNCERTAIN"}


def photo_path(name: str) -> Path:
    stem = Path(name).stem
    for p in (EXTRA / name, PHOTOS / f"{stem}.jpg"):
        if p.exists():
            return p
    src = next(RAW.glob(f"{stem}.*"))
    PHOTOS.mkdir(parents=True, exist_ok=True)
    out = PHOTOS / f"{stem}.jpg"
    subprocess.run(["sips", "-s", "format", "jpeg", "-Z", "1600", str(src), "--out", str(out)],
                   check=True, capture_output=True)
    return out


def extract(video: Path, t0: float, t1: float, every: float, side: int, out_dir: Path) -> int:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out_dir.mkdir(parents=True, exist_ok=True)
    n, t = 0, t0
    while t <= t1 + 1e-6:
        idx = int(round(t * fps))
        if idx >= n_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        s = side / max(h, w)
        frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / f"{video.stem}_t{t:07.2f}s.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        n, t = n + 1, t + every
    cap.release()
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="annotations/rome_zone2.csv")
    ap.add_argument("--every", type=float, default=0.5)
    ap.add_argument("--side", type=int, default=1280)
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(args.annotations, encoding="utf-8")) if r["poi_id"] not in SKIP]
    day = [r for r in rows if r["session"] != "zone2_night" and r["poi_id"].startswith("P")]
    night = [r for r in rows if r["session"] == "zone2_night"]
    in_db = {r["poi_id"] for r in day if r["poi_id"].startswith("P")}

    out = {k: Path(f"data/zone2_{k}") for k in ("reference", "test", "unknown")}
    for d in out.values():
        shutil.rmtree(d, ignore_errors=True)

    counts = Counter()
    for split, group in (("reference", day), ("night", night)):
        for r in group:
            if split == "reference":
                dest = out["reference"] / r["poi_id"]
            elif r["poi_id"] in in_db:
                dest = out["test"] / r["poi_id"]
            else:
                dest = out["unknown"] / r["poi_id"]
            if r["type"] == "photo":
                if split != "reference":
                    continue  # foto di sera: non usate (il test è sui video)
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy(photo_path(r["file"]), dest / f"{Path(r['file']).stem}.jpg")
                n = 1
            elif r["type"] == "video" and r["t_start"] == "":
                cap = cv2.VideoCapture(str(RAW / r["file"]))
                dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 30)
                cap.release()
                n = extract(RAW / r["file"], 0, dur, args.every, args.side, dest)
            else:
                n = extract(RAW / r["file"], float(r["t_start"]), float(r["t_end"]), args.every, args.side, dest)
            counts[(dest.parent.name, dest.name)] += n

    for k, d in out.items():
        sub = {p: c for (s, p), c in counts.items() if s == d.name}
        print(f"{d}: {sum(sub.values())} immagini, {len(sub)} classi -> " +
              ", ".join(f"{p}:{c}" for p, c in sorted(sub.items())))


if __name__ == "__main__":
    main()
