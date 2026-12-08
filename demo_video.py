"""GeoVision Explorer — rendering di una demo video da predizioni già calcolate.

Accetta:
  - results/demo_predictions.csv esportato dal notebook 02_roma_giorno_sera.ipynb;
  - results/rome_fusion_fixed.csv prodotto dalla fusione a pesi fissi.

NON esegue inferenza: visualizza predizioni offline sui video originali.
Non localizza i negozi con bounding box e non preserva l'audio originale.
"""

import argparse
import csv
import re
import unicodedata
from bisect import bisect_right
from pathlib import Path

import cv2

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


SAMPLE_RE = re.compile(r"^(?P<video>.+)_t(?P<time>\d+(?:\.\d+)?)s$")


def load_names(path: Path) -> dict[str, str]:
    if not path.exists():
        print(f"Avviso: {path} non trovato, userò gli identificativi POI.")
        return {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        return {r["poi_id"].strip(): r["name"].strip()
                for r in csv.DictReader(f) if r.get("poi_id") and r.get("name")}


def load_timeline(path: Path, video_stem: str, column: str = "auto") -> tuple[list[float], list[dict]]:
    if not path.exists():
        raise FileNotFoundError(f"Predizioni non trovate: {path}")
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        if "image" not in cols:
            raise ValueError(f"Manca la colonna 'image' nel CSV. Colonne: {cols}")
        if column == "auto":
            column = next((c for c in ("pred_temporal", "pred_fusion", "pred_frame", "pred") if c in cols), "")
        if column not in cols:
            raise ValueError(f"Colonna predizione '{column}' assente. Colonne: {cols}")
        items = []
        for r in reader:
            stem = Path(r["image"]).stem
            m = SAMPLE_RE.fullmatch(stem)
            if not m or m.group("video") != video_stem:
                continue
            t = float(m.group("time"))
            raw = r.get("pred_frame", "") if column != "pred_frame" else ""
            items.append((t, {"pred": r.get(column, "").strip(), "raw": raw.strip()}))

    if not items:
        raise ValueError(
            f"Nessun frame del video '{video_stem}' presente in {path}. "
            "Controlla il nome del video e che il CSV contenga predizioni per quel video."
        )
    items.sort(key=lambda x: x[0])
    times = [t for t, _ in items]
    return times, [r for _, r in items]


def get_font(size: int):
    if not HAS_PIL:
        return None
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


def draw_text(frame, lines: list[tuple[str, int, tuple[int, int, int]]]):
    """Disegna testo Unicode nel riquadro sinistro dell'immagine, su un fondo scuro."""
    h, w = frame.shape[:2]
    scale = min(w / 1280.0, h / 720.0)
    pad = max(12, round(24 * scale))
    top = max(12, round(20 * scale))
    panel_w = min(w - 2 * pad, max(270, round(650 * scale)))
    line_gap = max(6, round(10 * scale))
    line_heights = [max(18, round(sz * scale * 1.5)) for _, sz, _ in lines]
    panel_h = min(h - 2 * top, 2 * pad + sum(line_heights) + line_gap * (len(lines) - 1))

    overlay = frame.copy()
    cv2.rectangle(overlay, (pad, top), (pad + panel_w, top + panel_h), (18, 22, 30), -1)
    cv2.addWeighted(overlay, 0.83, frame, 0.17, 0, dst=frame)
    cv2.rectangle(frame, (pad, top), (pad + max(3, round(5 * scale)), top + panel_h), (112, 218, 98), -1)

    if HAS_PIL:
        crop = frame[top:top + panel_h, pad:pad + panel_w]
        pil = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil)
        y = pad
        for (msg, size, rgb), line_h in zip(lines, line_heights):
            font = get_font(max(14, round(size * scale)))
            draw.text((pad, y), msg, font=font, fill=rgb)
            y += line_h + line_gap
        frame[top:top + panel_h, pad:pad + panel_w] = cv2.cvtColor(
            __import__("numpy").array(pil), cv2.COLOR_RGB2BGR
        )
    else:
        y = top + pad + max(16, round(18 * scale))
        for (msg, size, rgb), line_h in zip(lines, line_heights):
            ascii_msg = unicodedata.normalize("NFKD", msg).encode("ascii", "ignore").decode()
            cv2.putText(frame, ascii_msg, (pad * 2, y), cv2.FONT_HERSHEY_SIMPLEX,
                        max(0.45, size * scale / 38), (rgb[2], rgb[1], rgb[0]), 2, cv2.LINE_AA)
            y += line_h + line_gap
    return frame


def annotate(frame, prediction: dict | None, names: dict[str, str]):
    if prediction is None:
        label = "Analisi in corso..."
        raw = ""
    else:
        poi = prediction["pred"]
        label = ("Locale non identificato" if poi.lower() in {"nessuna", "unknown", "-1", ""}
                 else names.get(poi, poi))
        raw_poi = prediction["raw"]
        raw = names.get(raw_poi, raw_poi) if raw_poi else ""
    lines = [
        ("GEOVISION EXPLORER", 22, (127, 239, 177)),
        ("PREDIZIONE DEL MODELLO", 17, (202, 207, 220)),
        (label, 29, (255, 255, 255)),
    ]
    if raw:
        lines.append((f"Singolo frame: {raw}", 17, (216, 224, 232)))
    lines.append(("Demo offline - predizioni pre-calcolate", 14, (175, 186, 197)))
    return draw_text(frame, lines)


def main():
    ap = argparse.ArgumentParser(description="Crea un video annotato con le predizioni GeoVision")
    ap.add_argument("--video", required=True, help="Video originale .MOV o .mp4")
    ap.add_argument("--predictions", default="results/demo_predictions.csv")
    ap.add_argument("--names", default="annotations/poi_names.csv")
    ap.add_argument("--column", default="auto", help="pred_temporal, pred_fusion, pred_frame o auto")
    ap.add_argument("--out", default=None, help="Percorso MP4 della demo")
    ap.add_argument("--max-width", type=int, default=1280)
    ap.add_argument("--preview", action="store_true", help="Mostra anche anteprima in finestra (premi q per fermare)")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.is_file():
        raise FileNotFoundError(f"Video non trovato: {video}")
    if args.max_width < 200:
        raise ValueError("--max-width deve essere almeno 200")

    times, pred = load_timeline(Path(args.predictions), video.stem, args.column)
    names = load_names(Path(args.names))
    out = Path(args.out) if args.out else Path("results") / f"demo_{video.stem}.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Impossibile aprire il video: {video}. Verifica il codec del file MOV.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if src_w <= 0 or src_h <= 0:
        cap.release()
        raise RuntimeError("Dimensioni del video non valide")
    factor = min(1.0, args.max_width / max(src_w, src_h))
    width, height = (max(2, round(src_w * factor) // 2 * 2),
                     max(2, round(src_h * factor) // 2 * 2))

    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Impossibile creare il video di output: {out}")

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (src_w, src_h) != (width, height):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            timestamp = frame_idx / fps
            match_idx = bisect_right(times, timestamp + 1e-4) - 1
            current = pred[match_idx] if match_idx >= 0 else None
            frame = annotate(frame, current, names)
            writer.write(frame)
            if args.preview:
                cv2.imshow("GeoVision Explorer - Demo", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("Anteprima interrotta dall'utente")
                    break
            frame_idx += 1
            if frame_idx % max(1, round(fps * 10)) == 0:
                print(f"Elaborati {frame_idx / fps:.0f} secondi di video...")
    finally:
        cap.release()
        writer.release()
        if args.preview:
            cv2.destroyAllWindows()

    print(f"Demo salvata: {out}")
    print(f"Fotogrammi video: {frame_idx} | predizioni associate: {len(times)}")
    print("Nota: MP4 generato senza traccia audio; le etichette identificano il locale principale nel video.")


if __name__ == "__main__":
    main()
