"""Prepara il dataset dei locali di Roma a partire da annotations/<sessione>.csv.

- reference: le foto (JPG convertite dalle HEIC) di ogni locale -> data/rome_reference/<POI>/
- test:      fotogrammi estratti dai video, uno ogni --every secondi -> data/rome_test/<POI>/
- unknown:   fotogrammi di locali che non hanno foto di riferimento -> data/rome_unknown/<POI>/
             (servono a verificare che il sistema sappia dire "non lo conosco")

Le righe MULTI (più locali nella stessa inquadratura) e UNKNOWN sono escluse per ora.

ATTENZIONE: foto e video della stessa uscita hanno la stessa luce e le stesse auto
parcheggiate, quindi i risultati sono ottimistici. La valutazione finale va fatta con
reference e test di uscite diverse (es. giorno -> notte).
"""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path("data/rome")
REF = Path("data/rome_reference")
TEST = Path("data/rome_test")
UNKNOWN = Path("data/rome_unknown")


def extract(video: Path, dest: Path, every: float) -> int:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * every))
    dest.mkdir(parents=True, exist_ok=True)
    idx = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            h, w = frame.shape[:2]
            s = 1280 / max(h, w)  # riduce a 1280 px sul lato lungo
            frame = cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(dest / f"{video.stem}_t{idx / fps:06.2f}s.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved += 1
        idx += 1
    cap.release()
    return saved


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotations", default="annotations/rome_day1.csv")
    ap.add_argument("--session-dir", default="day1_2026-12-02")
    ap.add_argument("--every", type=float, default=0.5, help="secondi tra due fotogrammi")
    args = ap.parse_args()

    raw = ROOT / f"{args.session_dir}_raw"
    photos = ROOT / f"{args.session_dir}_photos_jpg"
    rows = list(csv.DictReader(open(args.annotations, encoding="utf-8")))
    rows = [r for r in rows if r["poi_id"].startswith("P")]

    for out in (REF, TEST, UNKNOWN):
        if out.exists():
            shutil.rmtree(out)

    with_photos = {r["poi_id"] for r in rows if r["type"] == "photo"}
    ref_n, test_n, unk_n = Counter(), Counter(), Counter()
    for r in rows:
        poi, stem = r["poi_id"], Path(r["file"]).stem
        if r["type"] == "photo":
            dest = REF / poi
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(photos / f"{stem}.jpg", dest / f"{stem}.jpg")
            ref_n[poi] += 1
        elif poi in with_photos:
            test_n[poi] += extract(raw / r["file"], TEST / poi, args.every)
        else:
            unk_n[poi] += extract(raw / r["file"], UNKNOWN / poi, args.every)

    print(f"{'POI':<5}{'ref':>5}{'test':>6}{'unknown':>9}")
    for poi in sorted(set(ref_n) | set(test_n) | set(unk_n)):
        print(f"{poi:<5}{ref_n[poi]:>5}{test_n[poi]:>6}{unk_n[poi]:>9}")
    print(f"Totale: reference {sum(ref_n.values())}, test {sum(test_n.values())}, "
          f"unknown {sum(unk_n.values())}")


if __name__ == "__main__":
    main()
