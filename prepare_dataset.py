"""Divide le immagini del campione MMS-VPR in reference/test, una cartella per luogo.

Le immagini del campione sono tutte in "01 Images"; luogo e condizione sono nel nome:
    "05 Image street Eh-12-7_perspective 1_night.jpg"
    "Social media -temporal enhancement-S-1 2023 Event 6.jpg"

Split disponibili (--split):
  condition (default)  reference = giorno/sole (S-1: foto social 2019-2021)
                       test      = notte/pioggia (S-1: foto social 2022-2025)
                       -> test più difficile e senza immagini quasi identiche nei due gruppi.
  alternate            pari -> reference, dispari -> test. Solo per verificare la pipeline:
                       immagini consecutive quasi identiche finiscono in entrambi (data leakage).
"""
import argparse
import re
import shutil
from collections import defaultdict
from pathlib import Path

SRC = Path("data/mms_vpr/Sample dataset/01 Images")
REF = Path("data/mms_reference")
TEST = Path("data/mms_test")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PLACE_RE = re.compile(r"(?<![A-Za-z])((?:Eh|Ev|N|S)-\d+(?:-\d+)?)")
YEAR_RE = re.compile(r"\b(20\d\d)\b")
REFERENCE_CONDITIONS = {"daytime", "sunny"}
REFERENCE_MAX_YEAR = 2021


def parse(path: Path):
    """Restituisce (luogo, va_in_reference_con_split_condition)."""
    m = PLACE_RE.search(path.stem)
    if not m:
        return None, None
    place = m.group(1)
    year = YEAR_RE.search(path.stem)
    if year:  # foto social media: split temporale
        return place, int(year.group(1)) <= REFERENCE_MAX_YEAR
    condition = path.stem.rsplit("_", 1)[-1].lower()
    return place, condition in REFERENCE_CONDITIONS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["condition", "alternate"], default="condition")
    args = ap.parse_args()

    if not SRC.exists():
        raise SystemExit(f"Cartella non trovata: {SRC}. Eseguire prima download_dataset.py")

    by_place = defaultdict(list)
    skipped = []
    for p in sorted(SRC.iterdir()):
        if p.suffix.lower() not in EXTS:
            continue
        place, is_ref = parse(p)
        if place is None:
            skipped.append(p.name)
        else:
            by_place[place].append((p, is_ref))

    for out in (REF, TEST):
        if out.exists():
            shutil.rmtree(out)

    print(f"Split: {args.split}")
    print(f"{'luogo':<12}{'reference':>10}{'test':>8}")
    for place, items in sorted(by_place.items()):
        n_ref = 0
        for i, (img, is_ref) in enumerate(items):
            to_ref = is_ref if args.split == "condition" else i % 2 == 0
            dest = (REF if to_ref else TEST) / place
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dest / img.name)
            n_ref += to_ref
        print(f"{place:<12}{n_ref:>10}{len(items) - n_ref:>8}")
    if skipped:
        print(f"Ignorate (luogo non riconosciuto): {skipped}")


if __name__ == "__main__":
    main()
