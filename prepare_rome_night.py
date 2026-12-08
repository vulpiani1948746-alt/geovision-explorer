"""Prepara il test serale di GeoVision Explorer senza toccare il database diurno.

Input predefiniti:
- annotations/rome_night1.csv
- data/rome/night1_2026-12-04_raw/*.MOV
- data/rome/night1_2026-12-04_photos_jpg/*.jpg
- data/rome_reference/<poi_id>/*.jpg  (costruito dal prepare_rome.py diurno)

Output:
- data/rome_night_test/<poi_id>/*.jpg (locali già nel DB diurno)
- data/rome_night_unknown/<poi_id>/*.jpg (locali fuori DB)

Le righe MULTI e UNKNOWN vengono ignorate: richiedono annotazioni più specifiche.
Non elimina né sovrascrive cartelle preesistenti.
"""

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import cv2


def extract_frames(video: Path, dest: Path, every: float) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Impossibile aprire il video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise RuntimeError(f"FPS video non validi: {video}")
    step = max(1, round(fps * every))
    dest.mkdir(parents=True, exist_ok=True)
    idx = saved = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                height, width = frame.shape[:2]
                scale = min(1.0, 1280 / max(height, width))
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                                   interpolation=cv2.INTER_AREA)
                outfile = dest / f"{video.stem}_t{idx / fps:06.2f}s.jpg"
                if not cv2.imwrite(str(outfile), frame, [cv2.IMWRITE_JPEG_QUALITY, 90]):
                    raise RuntimeError(f"Impossibile salvare {outfile}")
                saved += 1
            idx += 1
    finally:
        cap.release()
    return saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--annotations", default="annotations/rome_night1.csv")
    p.add_argument("--session-dir", default="night1_2026-12-04")
    p.add_argument("--every", type=float, default=0.5)
    p.add_argument("--raw-root", default="data/rome")
    p.add_argument("--reference", default="data/rome_reference")
    p.add_argument("--out-test", default="data/rome_night_test")
    p.add_argument("--out-unknown", default="data/rome_night_unknown")
    args = p.parse_args()

    if args.every <= 0:
        p.error("--every deve essere positivo")
    annotations = Path(args.annotations)
    raw_dir = Path(args.raw_root) / f"{args.session_dir}_raw"
    photos_dir = Path(args.raw_root) / f"{args.session_dir}_photos_jpg"
    reference = Path(args.reference)
    out_test, out_unknown = Path(args.out_test), Path(args.out_unknown)

    # Non cancelliamo dati precedenti e non consentiamo duplicazioni inattese.
    for path in (out_test, out_unknown):
        if path.exists() and any(path.iterdir()):
            raise FileExistsError(
                f"Output già popolato: {path}. Per sicurezza rinominalo o spostalo prima di rilanciare."
            )
    if not annotations.is_file():
        raise FileNotFoundError(f"Annotazioni mancanti: {annotations}")
    if not reference.is_dir():
        raise FileNotFoundError(f"Database diurno mancante: {reference}. Esegui prima prepare_rome.py.")
    known = {d.name for d in reference.iterdir() if d.is_dir() and any(d.glob("*.jpg"))}
    if not known:
        raise RuntimeError(f"Nessuna immagine JPG nelle sottocartelle di {reference}")

    with annotations.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r.get("poi_id", "").startswith("P")]
    missing = []
    jobs = []
    for row in rows:
        name = row["file"].strip()
        stem = Path(name).stem
        typ = row["type"].strip().lower()
        if typ == "photo":
            src = photos_dir / f"{stem}.jpg"
        elif typ == "video":
            src = raw_dir / name
        else:
            continue
        if not src.is_file():
            missing.append(str(src))
        jobs.append((row["poi_id"], typ, src))

    if missing:
        raise FileNotFoundError(
            f"Mancano {len(missing)} file originali. Controlla prima i percorsi:\n"
            + "\n".join(" - " + m for m in missing[:20])
            + (f"\n ... e altri {len(missing) - 20}" if len(missing) > 20 else "")
        )

    counts_known, counts_unknown = Counter(), Counter()
    for poi, typ, source in jobs:
        destination = (out_test if poi in known else out_unknown) / poi
        destination.mkdir(parents=True, exist_ok=True)
        n = 0
        if typ == "photo":
            shutil.copy2(source, destination / source.name)
            n = 1
        elif typ == "video":
            n = extract_frames(source, destination, args.every)
        (counts_known if poi in known else counts_unknown)[poi] += n

    print(f"Locali noti nel DB diurno: {len(known)}")
    print(f"Test serale: {sum(counts_known.values())} immagini")
    print(f"Sconosciuti: {sum(counts_unknown.values())} immagini")
    print("Distribuzione per POI (test):", dict(sorted(counts_known.items())))
    print("Distribuzione per POI (unknown):", dict(sorted(counts_unknown.items())))
    print(f"Output: {out_test} | {out_unknown}")


if __name__ == "__main__":
    main()
