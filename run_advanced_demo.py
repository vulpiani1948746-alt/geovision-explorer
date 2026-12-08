"""Analizza un video nuovo con GeoVisionEngine e (opzionale) produce il video annotato.

Esempi (dalla root del progetto):
    python3 run_advanced_demo.py --video data/rome/night1_2026-12-04_raw/IMG_9115.MOV
    python3 run_advanced_demo.py --video mio_video.mp4 --every 1.0 --ocr-every 2 --no-render
    python3 run_advanced_demo.py --rebuild-models          # riaddestra fusione + open-set (solo giorno)

Uscite in results/advanced_demo/<nome_video>/: frames.csv, segments.csv, timings.csv, summary.json,
<nome_video>_annotato.mp4. Il ground truth NON viene mai letto.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", help="percorso del video (.MOV, .mp4, ...)")
    ap.add_argument("--every", type=float, default=0.5, help="secondi tra due fotogrammi analizzati")
    ap.add_argument("--ocr-every", type=int, default=1, help="OCR su 1 fotogramma analizzato ogni k")
    ap.add_argument("--max-seconds", type=float, default=None, help="analizza solo i primi secondi")
    ap.add_argument("--device", default="auto", help="auto | mps | cuda | cpu")
    ap.add_argument("--no-render", action="store_true", help="non produrre il video annotato")
    ap.add_argument("--no-boxes", action="store_true", help="niente riquadri OCR nel video")
    ap.add_argument("--rebuild-models", action="store_true", help="ricostruisce fusione e open-set")
    args = ap.parse_args()

    from geovision_engine import OUT_DIR, Config, GeoVisionEngine, check_dependencies
    deps = check_dependencies()
    missing = deps[(~deps["presente"]) & deps["obbligatorio"]]
    if len(missing):
        sys.exit("Dipendenze mancanti: " + ", ".join(missing["modulo"]) +
                 "\nInstalla con: python3 -m pip install -r requirements_advanced.txt")

    eng = GeoVisionEngine(Config(device=args.device, every=args.every, ocr_every=args.ocr_every))
    eng.load_or_build(rebuild=args.rebuild_models)
    if not args.video:
        return
    video = Path(args.video)
    if not video.is_absolute():
        video = (Path.cwd() / video).resolve()
    res = eng.analyze_video(video, every=args.every, ocr_every=args.ocr_every, max_seconds=args.max_seconds)
    out = OUT_DIR / video.stem
    res.save(out)
    print(json.dumps(res.summary, indent=2, ensure_ascii=False))
    print(res.segments.to_string(index=False))
    print(res.timings.to_string(index=False))
    if not args.no_render:
        from geovision_render import render_video
        mp4 = render_video(res, eng.db.names, out / f"{video.stem}_annotato.mp4", show_boxes=not args.no_boxes,
                           max_seconds=args.max_seconds)
        print("Video annotato:", mp4)


if __name__ == "__main__":
    main()
