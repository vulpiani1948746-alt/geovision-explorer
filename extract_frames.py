"""Estrae un frame ogni N secondi da un video, in data/frames/<nome_video>/.

Esempio:
    python extract_frames.py data/videos/video1.mp4 --every 1.0

I frame vanno poi spostati a mano nelle cartelle dei singoli locali per l'annotazione.
"""
import argparse
from pathlib import Path

import cv2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--every", type=float, default=1.0, help="secondi tra due frame")
    ap.add_argument("--out", default="data/frames")
    args = ap.parse_args()

    video = Path(args.video)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Impossibile aprire {video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * args.every))
    out_dir = Path(args.out) / video.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    idx = saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            t = idx / fps
            cv2.imwrite(str(out_dir / f"{video.stem}_t{t:07.2f}s.jpg"), frame)
            saved += 1
        idx += 1
    cap.release()
    print(f"Salvati {saved} frame in {out_dir} (fps video: {fps:.1f}, un frame ogni {step})")


if __name__ == "__main__":
    main()
