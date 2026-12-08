"""Demo dal vivo con la webcam (estensione facoltativa - DA TESTARE IN LOCALE).

Usa esattamente la stessa elaborazione dei video (LiveSession di geovision_engine): ogni `--every`
secondi prende il fotogramma corrente, lo analizza e mostra il risultato sopra l'immagine.
Premere q per uscire. Su macOS il terminale/VS Code deve avere il permesso di usare la fotocamera
(Impostazioni di Sistema > Privacy e sicurezza > Fotocamera).

    python3 webcam_demo.py --camera 0 --every 1.0 --ocr-every 2
"""
import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--every", type=float, default=1.0, help="secondi tra due analisi")
    ap.add_argument("--ocr-every", type=int, default=2)
    args = ap.parse_args()

    from geovision_engine import UNKNOWN, GeoVisionEngine, LiveSession
    eng = GeoVisionEngine().load_or_build()
    print(f"Preparo i punti SIFT del database... {eng.warmup():.1f} s")
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("Webcam non disponibile (permesso negato o indice --camera sbagliato)")
    sess = LiveSession(eng, "webcam", args.ocr_every)
    t0, last, row = time.time(), -1e9, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = time.time() - t0
        if t - last >= args.every:
            row = sess.process(frame, t)
            last = t
        if row:
            name = row["nome_finale"]
            col = (160, 160, 160) if row["pred_finale"] == UNKNOWN else (0, 200, 255)
            cv2.rectangle(frame, (0, frame.shape[0] - 90), (frame.shape[1], frame.shape[0]), (20, 20, 20), -1)
            cv2.putText(frame, name, (20, frame.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 2)
            cv2.putText(frame, f"conf {row['conf_liscia']:.2f}  p(noto) {row['p_known']:.2f}  "
                               f"OCR: {row['ocr_match'] or '-'}  inlier {row['inlier_scelto']}",
                        (20, frame.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1)
        cv2.imshow("GeoVision Explorer - webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
