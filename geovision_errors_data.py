"""Dati comuni alle analisi post-congelamento (fasi B, C, D). SOLO lettura del sistema congelato.

Riusa geovision_textinplace.compute() (stesse immagini, stesse viste del database, stessi candidati) e il modello
congelato. Niente viene riaddestrato; Piazza Bologna non viene letta. Il risultato sta in una cache locale.
"""
import pickle
import warnings
from pathlib import Path

import geovision_engine as ge
import geovision_hybrid as hy
import geovision_text_ocr as gto
import geovision_textinplace as gt

ROOT = ge.ROOT
OUT = ROOT / "results" / "analisi_errori"
CACHE = OUT / "cache" / "base.pkl"


def base(refresh=False) -> dict:
    """{rows, scores, db_text, pois, db_keys, db_y, P (fusione), E (sistema), links, names, kw, idf}"""
    warnings.filterwarnings("ignore")
    assert hy.verify_frozen() == [], "il metodo congelato è cambiato"
    if CACHE.exists() and not refresh:
        return pickle.loads(CACHE.read_bytes())
    gt.load_ocr = gto.load_ocr                       # letture delle foto rifatte qui (stesso EasyOCR)
    eng, rows, scores, db_text = gt.compute()
    P = gt.fusion_rankings(eng, rows, scores)
    E = gt.full_system(eng, rows, scores, P)
    out = {"rows": rows, "scores": scores, "db_text": db_text, "pois": eng.db.pois, "db_keys": eng.db.keys,
           "db_y": eng.db.y, "P": P, "E": E, "kw": eng.db.kw, "idf": eng.db.idf,
           "links": hy.poi_links(), "names": ge.load_names(eng.cfg)}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(out))
    return out


if __name__ == "__main__":
    b = base(refresh=True)
    print(len(b["rows"]), "immagini ->", CACHE.relative_to(ROOT))
