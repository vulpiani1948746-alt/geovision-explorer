"""Divide le immagini del campione MMS-VPR in reference/test, una cartella per luogo.

ATTENZIONE: lo split alterna le immagini ordinate (pari -> reference, dispari -> test).
Serve solo a verificare la pipeline: immagini consecutive quasi identiche finiscono
in entrambi i gruppi (data leakage). Per gli esperimenti veri separare per video/sessione.

L'etichetta del luogo è il nome della prima sottocartella dentro "01 Images";
se le immagini sono tutte nella stessa cartella, si usa il prefisso del nome file
prima di "_". Controllare il riepilogo stampato alla fine.
"""
import shutil
from collections import defaultdict
from pathlib import Path

SRC = Path("data/mms_vpr/Sample dataset/01 Images")
REF = Path("data/mms_reference")
TEST = Path("data/mms_test")
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def label_for(path: Path) -> str:
    rel = path.relative_to(SRC)
    if len(rel.parts) > 1:
        return rel.parts[0]
    return path.stem.split("_")[0]


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"Cartella non trovata: {SRC}. Eseguire prima download_dataset.py")

    by_place = defaultdict(list)
    for p in sorted(SRC.rglob("*")):
        if p.suffix.lower() in EXTS:
            by_place[label_for(p)].append(p)

    for out in (REF, TEST):
        if out.exists():
            shutil.rmtree(out)

    print(f"{'luogo':<15}{'reference':>10}{'test':>8}")
    for place, images in sorted(by_place.items()):
        for i, img in enumerate(images):
            dest = (REF if i % 2 == 0 else TEST) / place
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(img, dest / img.name)
        n_ref = (len(images) + 1) // 2
        print(f"{place:<15}{n_ref:>10}{len(images) - n_ref:>8}")


if __name__ == "__main__":
    main()
