"""Fase B, controllo a occhio: perché di sera l'insegna giusta non viene letta?

Campione: di sera, le immagini in cui EasyOCR NON ha letto una parola distintiva dell'insegna giusta, una ogni 4 in ordine
di video e tempo (scelta meccanica, fatta prima di guardare). Per ognuna si disegnano i riquadri trovati e si annota:

  non_visibile   il NOME del locale non è nell'inquadratura (tagliato, coperto, o si vede solo una parola generica)
  illeggibile    il nome è inquadrato ma non si legge nemmeno a occhio (di taglio, sfocato, piccolo, bruciato dalla luce)
  non_trovata    si legge a occhio, ma nessun riquadro di EasyOCR lo copre                      (errore di RILEVAMENTO)
  letta_male     un riquadro copre il nome, ma le lettere sono sbagliate                        (errore di LETTURA)
  nome_generico  l'insegna non ha parole distintive ("Bar Gelateria"): il testo da solo non può identificarla

Le annotazioni in annotations/controllo_visivo_testo.csv sono preliminari (un solo annotatore, a occhio sulle tavole): vanno
ricontrollate a mano prima di citarle nella relazione. Non sono mai usate da nessun metodo.

  python geovision_errors_visual.py tavole    -> results/analisi_errori/controllo_visivo/ (immagini: NON su GitHub)
  python geovision_errors_visual.py riassunto -> results/analisi_errori/controllo_visivo.csv
"""
import sys

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import geovision_engine as ge
import geovision_text_ocr as gto
from geovision_errors_data import OUT

DIR, ANN = OUT / "controllo_visivo", ge.ROOT / "annotations" / "controllo_visivo_testo.csv"
STEP, PER = 4, 4


def sample():
    d = pd.read_pickle(OUT / "cache/per_immagine.pkl")
    x = d[(d.insieme == "sera") & ~d.testo.str.startswith("4")].sort_values(["video", "t", "key"])
    return x.iloc[::STEP].reset_index(drop=True)


def sheets():
    s, boxes, names = sample(), gto.load_ocr_boxes(), ge.load_names(ge.Config())
    DIR.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
    for n in range(0, len(s), PER):
        tiles = []
        for i, r in s.iloc[n:n + PER].iterrows():
            im = Image.open(ge.abs_of(r.key)).convert("RGB")
            dr = ImageDraw.Draw(im)
            k = max(im.size) / 1280
            for t, c, box in boxes(r.key):
                dr.polygon([tuple(p) for p in box], outline="#00ff66", width=int(3 * k))
            im.thumbnail((900, 900))
            tile = Image.new("RGB", (900, im.height + 60), "white")
            tile.paste(im, (0, 60))
            ImageDraw.Draw(tile).text((4, 4), f"#{i} {names[r.vero]} | {r.video} {r.t:g}s | {r.testo[:22]}\n"
                                      + " / ".join(t for t, *_ in boxes(r.key))[:85], fill="black", font=font)
            tiles.append(tile)
        h = max(t.height for t in tiles)
        sheet = Image.new("RGB", (910 * 2, (h + 8) * ((len(tiles) + 1) // 2)), "white")
        for j, t in enumerate(tiles):
            sheet.paste(t, (910 * (j % 2), (h + 8) * (j // 2)))
        sheet.save(DIR / f"tavola_{n // PER:02d}.jpg", quality=85)
    print(len(s), "immagini in", -(-len(s) // PER), "tavole")


def summary():
    s = sample()[["key", "video", "vero", "testo"]].join(pd.read_csv(ANN).set_index("n").esito)
    assert s.esito.notna().all()
    t = s.groupby("esito").agg(immagini=("key", "size"), video=("video", "nunique"), locali=("vero", "nunique"))
    t["%"] = (100 * t.immagini / len(s)).round(1)
    t.reset_index().to_csv(OUT / "controllo_visivo.csv", index=False)
    print(t, "\n", pd.crosstab(s.testo, s.esito), "\n", pd.crosstab(s.vero, s.esito))


if __name__ == "__main__":
    {"tavole": sheets, "riassunto": summary}[sys.argv[1]]()
