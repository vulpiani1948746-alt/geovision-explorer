"""Fase C - letture EasyOCR delle FOTO (39 di riferimento + 23 di sera) che servono al confronto query-riferimento.

I fotogrammi dei video sono già in results/open_world/cache/ocr.json. Le foto no: le compagne le hanno lette sul loro
computer e (giustamente) non hanno pubblicato il testo grezzo. Qui si rileggono con lo stesso lettore del progetto
(EasyOCR, en+it, nessuna elaborazione) e si salvano in una cartella nuova, che resta fuori da GitHub.
"""
import json
from pathlib import Path

import geovision_engine as ge
from geovision_experiments import list_set

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "testo_riferimenti"
FILE = OUT / "cache" / "ocr_foto.json"


def load_ocr():
    """key -> [(testo, confidenza)]: stessa interfaccia di geovision_textinplace.load_ocr."""
    boxes = load_ocr_boxes()
    return lambda key: [(t, c) for t, c, *_ in boxes(key)]


def load_ocr_boxes():
    frames = json.loads((ROOT / "results/open_world/cache/ocr.json").read_text())["items"]
    photos = json.loads(FILE.read_text())["items"]

    def get(key):
        if key in photos:
            return photos[key]
        name = key.split("/")[-1]
        return frames[f"results/open_world/frames/{name.split('_t')[0]}/{name}"]
    return get


if __name__ == "__main__":
    keys = [k for f in ("data/rome_reference", "data/rome_night_test", "data/rome_night_unknown")
            for k in list_set(f)[0] if ge.video_of(k) is None]
    items = json.loads(FILE.read_text())["items"] if FILE.exists() else {}
    enc = ge.Encoders(ge.Config())
    for k in keys:
        if k not in items:
            items[k] = enc.read_text(ge.abs_of(k))
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps({"lettore": "easyocr en+it, senza elaborazioni", "items": items}, ensure_ascii=False))
    print(len(items), "foto lette ->", FILE.relative_to(ROOT))
