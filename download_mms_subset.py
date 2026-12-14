"""Scarica le immagini di MMS-VPR completo (Images.tar.gz, ~2.1 GB) ed estrae solo
un sottoinsieme di luoghi vicini in data/mms_full/<luogo>/. L'archivio viene poi cancellato.

Default: le prime tre righe della mappa, cioè gli incroci N-1-*, N-2-*, N-3-* e i tratti
di strada Eh-1-*, Eh-2-*, Eh-3-* (25 luoghi, ~8.300 immagini, ~160 MB).

Le immagini sono piccole (256 px di larghezza): adatte al riconoscimento visivo,
non all'OCR delle insegne.
"""
import argparse
import re
import tarfile
from pathlib import Path

from huggingface_hub import hf_hub_download

DEFAULT_PATTERN = r"^(N-[123]-\d+|Eh-[123]-\d+)$"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--places", default=DEFAULT_PATTERN, help="regex sui codici dei luoghi")
    ap.add_argument("--out", default="data/mms_full")
    ap.add_argument("--keep-archive", action="store_true")
    args = ap.parse_args()

    archive = Path(hf_hub_download(
        "Yiwei-Ou/MMS-VPR", "Images.tar.gz", repo_type="dataset",
        local_dir="data/mms_full_archive",
    ))
    keep = re.compile(args.places)
    out = Path(args.out)
    counts = {}
    with tarfile.open(archive, "r:gz") as tar:
        for m in tar:
            parts = m.name.split("/")  # Images/<luogo>/<file>
            if not m.isfile() or len(parts) != 3 or ".." in parts or not keep.match(parts[1]):
                continue
            dest = out / parts[1] / parts[2]
            dest.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(m) as f:
                dest.write_bytes(f.read())
            counts[parts[1]] = counts.get(parts[1], 0) + 1

    
    if not args.keep_archive:
        archive.unlink(missing_ok=True)

    print(
        f"Estratte {sum(counts.values())} immagini "
        f"da {len(counts)} luoghi in {out}"
    )

if __name__ == "__main__":
    main()
