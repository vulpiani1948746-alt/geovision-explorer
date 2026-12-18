"""GeoVision Explorer - fase B: analisi sistematica degli errori (dopo il congelamento, solo lettura).

Due analisi SEPARATE:
  1. retrieval e testo  (per immagine, zona 1: giorno 400, sera 299)
       dove finisce il locale giusto nella classifica visiva, che cosa ha letto EasyOCR, che cosa cambia il riordino
  2. sistema completo   (sera: 299 immagini note + 49 sconosciute; video: 35 passaggi di un locale)
       primo stadio che fallisce: candidati -> fusione -> media temporale -> open-set -> annuncio -> mappa

Regola: una causa si scrive solo se i dati la dimostrano. Quando EasyOCR non legge l'insegna, l'OCR da solo non può dire
se l'insegna non si vedeva, non è stata trovata o è stata letta male: quei casi restano "da guardare" e li separa solo
un controllo a occhio su un campione (geovision_errors_visual.py).

I fotogrammi dello stesso video si somigliano: le percentuali per fotogramma non sono prove indipendenti. Per questo
ci sono anche i conteggi per video. Piazza Bologna non viene letta.

  python geovision_errors.py   -> results/analisi_errori/*.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

import geovision_engine as ge
import geovision_hybrid as hy
import geovision_openworld as ow
import geovision_textinplace as gt
from geovision_errors_data import OUT, base

K_SHOP = 5                                       # "top-K" = primi 5 locali, come nei candidati del sistema
A, C1 = "A visivo", "C1 parole approssimate"


# ---- che cosa è stato letto -------------------------------------------------------------------------------
def sign_words(b) -> dict:
    """{locale: (parole distintive, parole generiche)} dell'insegna, da poi_names.csv. Generica = nella lista del
    progetto (bar, gelateria, ...) oppure parola chiave di più locali."""
    df = {}
    for ws in b["kw"].values():
        for w in ws:
            df[w] = df.get(w, 0) + 1
    gen = lambda w: w in ow.GENERIC or df[w] > 1
    return {p: ({w for w in ws if not gen(w)}, {w for w in ws if gen(w)}) for p, ws in b["kw"].items()}


def best_ratio(read: set, target: set) -> float:
    return max((fuzz.ratio(a, t) / 100 for a in read for t in target), default=0.0)


def text_state(read: set, dist: set, gen: set) -> str:
    if not read:
        return "0 nessuna parola letta"
    if best_ratio(read, dist) >= gt.MIN_SIM:
        return "4 parola distintiva giusta"
    if best_ratio(read, gen) >= gt.MIN_SIM:
        return "3 solo parola generica giusta"
    if best_ratio({w for w in read if len(w) >= 4}, {w for w in dist if len(w) >= 5}) >= 0.6:
        return "2 quasi giusta (0,6-0,8)"
    return "1 letto altro"


# ---- tabella per immagine ---------------------------------------------------------------------------------
def per_image(b) -> pd.DataFrame:
    links, pois = b["links"], b["pois"]
    same = lambda a, c: a == c or hy.entity_of_poi(a, links) == hy.entity_of_poi(c, links)
    rank_of = lambda ranking, y: next((i for i, p in enumerate(ranking, 1) if same(p, y)), 99)
    M = {A: lambda r: (gt.place_ranking(np.argsort(-r["vis"], kind="stable"), r["db_y"]), False),
         "B1 TextInPlace cifre": lambda r: gt.rerank(r, lambda r, d: gt.exact_score(r["q"][1], b["db_text"][d][1])),
         "B2 TextInPlace senza filtro": lambda r: gt.rerank(r, lambda r, d: gt.exact_score(r["q"][0], b["db_text"][d][0])),
         C1: lambda r: gt.rerank(r, lambda r, d: gt.fuzzy_score(r["q"][2], b["db_text"][d][2])),
         "C2 parole contro nomi": lambda r: gt.rerank(r, lambda r, d: r["T"][pois.index(d.split("/")[-2])])}
    words, rng, rows = sign_words(b), np.random.default_rng(0), []
    for r in b["rows"]:
        y, s, P, row = r["vero"], b["scores"][r["key"]], b["P"][r["key"]], {}
        row.update(insieme=r["insieme"], key=r["key"], video=r["video"] or "foto", t=ge.time_of(r["key"]), vero=y)
        known = r["insieme"] != "sera_sconosciuti"
        for m, f in M.items():
            ranking, used = f(r)
            row[m] = ranking[0]
            row[f"ok {m}"] = known and same(ranking[0], y)
            if m == A:
                row["posto visivo"] = rank_of(ranking, y) if known else None
            else:
                row[f"usa {m}"] = used
        if known:
            row["posto CLIP"] = rank_of(list(np.array(pois)[np.argsort(-s.sc)]), y)
            row["posto DINOv2"] = rank_of(list(np.array(pois)[np.argsort(-s.sd)]), y)
            row["nei candidati"] = any(same(pois[c], y) for c in s.cands)
            row["testo"] = text_state(r["q"][2], *words[y])
            other = rng.choice([p for p in words if not same(p, y)])          # controllo: insegna di un altro locale
            row["testo (insegna a caso)"] = text_state(r["q"][2], *words[other])
            top = np.argsort(-r["vis"], kind="stable")[:gt.K]
            right = [r["db_keys"][i] for i in top if same(r["db_y"][i], y)]
            row["rif giusti nei 10"] = len(right)
            row["rif giusti con parola distintiva"] = sum(best_ratio(b["db_text"][d][2], words[y][0]) >= gt.MIN_SIM
                                                          for d in right)
            row["letto"] = " ".join(sorted(r["q"][2]))
        row["fusione"] = pois[int(P.argmax())]
        row["sistema"] = b["E"][r["key"]]
        rows.append(row)
    d = pd.DataFrame(rows)
    d["ok fusione"] = [k != "sera_sconosciuti" and same(a, y) for k, a, y in zip(d.insieme, d.fusione, d.vero)]
    return d


def count(s, n=None, name="immagini"):
    c = s.value_counts().sort_index()
    return pd.DataFrame({name: c, "%": (100 * c / (n or len(s))).round(1)})


# ---- 1. retrieval e testo ---------------------------------------------------------------------------------
def retrieval(d):
    rows = []
    for ins in ("giorno", "sera"):
        x = d[d.insieme == ins]
        for m, col in (("CLIP", "posto CLIP"), ("DINOv2", "posto DINOv2"), ("CLIP + DINOv2 (A)", "posto visivo")):
            p = x[col]
            rows.append({"insieme": ins, "metodo": m, "immagini": len(x), "primo": (p == 1).sum(),
                         "2. nei primi 5 ma non primo": ((p > 1) & (p <= K_SHOP)).sum(),
                         "1. fuori dai primi 5": (p > K_SHOP).sum(),
                         "R@1 %": round(100 * (p == 1).mean(), 1), "R@5 %": round(100 * (p <= K_SHOP).mean(), 1)})
        rows.append({"insieme": ins, "metodo": "candidati del sistema (CLIP5 + DINOv2 5 + OCR1)", "immagini": len(x),
                     "1. fuori dai primi 5": (~x["nei candidati"].astype(bool)).sum(),
                     "R@5 %": round(100 * x["nei candidati"].astype(bool).mean(), 1)})
    return pd.DataFrame(rows)


def text_failure(d):
    """Caso 5: la parola distintiva GIUSTA è stata letta nella query, ma il riordino C1/B2 non mette primo il locale."""
    rows = []
    for ins in ("giorno", "sera"):
        x = d[(d.insieme == ins) & d.testo.str.startswith("4")]
        for m in ("B2 TextInPlace senza filtro", C1, "C2 parole contro nomi"):
            bad = x[~x[f"ok {m}"].astype(bool)]
            a = bad["rif giusti nei 10"] == 0
            c = ~a & (bad["rif giusti con parola distintiva"] == 0)
            rows.append({"insieme": ins, "metodo": m, "parola giusta letta": len(x), "locale comunque sbagliato": len(bad),
                         "nessuna foto giusta tra le 10": a.sum(), "foto giusta senza la parola leggibile": c.sum(),
                         "parola anche nel riferimento, ma vince un altro": (~a & ~c).sum()})
    return pd.DataFrame(rows)


def rerank_effect(d):
    rows = []
    for ins in ("giorno", "sera"):
        x = d[d.insieme == ins]
        a = x[f"ok {A}"].astype(bool)
        for m in ("B1 TextInPlace cifre", "B2 TextInPlace senza filtro", C1, "C2 parole contro nomi", "fusione"):
            o = x[f"ok {m}"].astype(bool)
            fix, brk = x[~a & o], x[a & ~o]
            rows.append({"insieme": ins, "metodo": m, "7. corregge": len(fix), "6. peggiora": len(brk),
                         "saldo": len(fix) - len(brk), "video con correzioni": fix.video.nunique(),
                         "video con peggioramenti": brk.video.nunique(), "R@1 %": round(100 * o.mean(), 1)})
    return pd.DataFrame(rows)


# ---- 2. sistema completo ----------------------------------------------------------------------------------
def system_frames(d, b):
    """Primo stadio che fallisce, sera. La scelta dopo la media temporale viene ricalcolata con il codice congelato."""
    links, pois = b["links"], b["pois"]
    same = lambda a, c: a == c or hy.entity_of_poi(a, links) == hy.entity_of_poi(c, links)
    choice = {}
    for _, g in d[d.insieme == "sera"].groupby(d.video.where(d.video != "foto", d.key)):
        st = ge.TemporalState(ge.Config().n_temporal)
        for k in g.sort_values("t").key:
            choice[k] = pois[st.push(b["P"][k])[2]]
    x = d[d.insieme == "sera"].copy()
    x["dopo la media"] = x.key.map(choice)
    ok_t = np.array([same(a, y) for a, y in zip(x["dopo la media"], x.vero)])
    acc = x.sistema.notna()
    stage = np.where(ok_t & acc, "ok: nome giusto",
             np.where(ok_t, "8. scelta giusta, rifiutata dall'open-set",
              np.where(~x["nei candidati"].astype(bool), "1. locale giusto fuori dai candidati",
               np.where(x["ok fusione"], "media temporale: peggiora", "fusione: candidato giusto non scelto"))))
    x["stadio"] = stage
    x["nome detto sbagliato"] = acc & ~ok_t
    x["media corregge"] = ok_t & ~x["ok fusione"]
    return x


def system_videos():
    """35 passaggi: un locale in un video. Regola di annuncio congelata + controllo GPS (notebook 08)."""
    import geovision_fast as gf
    links, loc = hy.poi_links(), hy.db_locations()
    names = pd.read_csv(gf.ROOT / "annotations/poi_names.csv").set_index("poi_id").name.to_dict()
    out, frames = [], []
    for scen, v, light, pois, C, M, pos in gf.load():
        if scen == "zona2":
            continue
        ev = gf.evidence(C, M, links, names, pos, loc)
        ann = gf.announce(C.t.values, ev, "congelata").drop_duplicates("entita").set_index("entita").t
        for p in pois:
            e = hy.entity_of_poi(p, links)
            in_db = scen == "noto" and (gf.ROOT / "data/rome_reference" / p).exists()
            on_map = e.startswith("osm:")
            lab = np.array([bool(l) and l[0] == e for l, _ in ev])
            chosen = np.array([hy.entity_of_poi(q, links) == e for q in C.poi_scelto]) if in_db else np.zeros(len(C), bool)
            read = np.array([isinstance(n, str) and hy.entity_of_osm(n) == e for n in M.pred])
            if e in ann.index:
                why = "ok: annunciato"
            elif lab.any():
                why = "9. riconosciuto in qualche fotogramma, mai annunciato (stabilizzazione)"
            elif in_db and chosen.any():
                why = "8. scelto dal database, sempre rifiutato (open-set/GPS)"
            elif in_db:
                why = "database: mai scelto il locale giusto"
            elif not on_map:
                why = "10. non nel database e non su OpenStreetMap"
            else:
                why = "su OpenStreetMap, ma il nome non viene mai letto"
            out.append({"scenario": scen, "video": v, "luce": light, "locale": p, "nome": names.get(p, p),
                        "nel database": in_db, "su OSM": on_map, "fotogrammi": len(C), "fot. etichetta giusta": lab.sum(),
                        "fot. scelta giusta del database": chosen.sum(), "fot. letto dalla mappa": read.sum(),
                        "primo fotogramma giusto (s)": C.t.values[lab.argmax()] if lab.any() else np.nan,
                        "annuncio (s)": ann.get(e, np.nan), "esito": why})
    return pd.DataFrame(out)


if __name__ == "__main__":
    pd.set_option("display.width", 230, "display.max_columns", 30, "display.max_colwidth", 60)
    b = base()
    OUT.mkdir(parents=True, exist_ok=True)
    d = per_image(b)
    old = pd.read_csv(gt.OUT / "per_immagine.csv")                  # controllo: stessi esiti della tabella delle compagne
    pairs = {A: "A  solo", "B1 TextInPlace cifre": "B1", "B2 TextInPlace senza filtro": "B2", C1: "C1",
             "C2 parole contro nomi": "C2", "fusione": "D "}
    for m, tag in pairs.items():
        o = old[old.metodo.str.startswith(tag)].set_index("key").top1
        mine = d.set_index("key")[f"ok {m}"].astype(bool)
        print(f"controllo {m:30s} esiti diversi dalla tabella pubblicata: {(o.loc[mine.index].values != mine.values).sum()}")
    d.drop(columns=["letto"]).to_csv(OUT / "per_immagine.csv", index=False)
    d.to_pickle(OUT / "cache/per_immagine.pkl")
    T = {"retrieval": retrieval(d), "riordino": rerank_effect(d), "testo_giusto_ma_fallisce": text_failure(d)}
    k = d[d.insieme != "sera_sconosciuti"]
    T["testo_letto"] = pd.concat([count(g.testo).assign(insieme=i, controllo_insegna_a_caso=g["testo (insegna a caso)"]
                                  .value_counts()) for i, g in k.groupby("insieme")]).reset_index()
    T["testo_per_visivo"] = k.assign(visivo=np.where(k[f"ok {A}"].astype(bool), "visivo giusto", "visivo sbagliato")) \
        .groupby(["insieme", "visivo", "testo"]).size().unstack(fill_value=0).reset_index()
    x = system_frames(d, b)
    x.drop(columns=["letto"]).to_csv(OUT / "sistema_per_immagine.csv", index=False)
    T["sistema_stadi"] = count(x.stadio).reset_index()
    T["sistema_stadi_per_locale"] = x.groupby(["vero", "stadio"]).size().unstack(fill_value=0).reset_index()
    T["confusioni_sera"] = x[~x["ok fusione"]].groupby(["vero", "fusione"]).agg(immagini=("key", "size"), video=("video", "nunique")) \
        .reset_index().sort_values("immagini", ascending=False)
    V = system_videos()
    V.to_csv(OUT / "sistema_passaggi.csv", index=False)
    T["sistema_passaggi_esiti"] = V.groupby(["scenario", "luce", "esito"]).size().rename("passaggi").reset_index()
    for n, t in T.items():
        t.to_csv(OUT / f"{n}.csv", index=False)
        print(f"\n== {n}\n{t.to_string(index=False)}")
    u = d[d.insieme == "sera_sconosciuti"]
    print("\nmedia temporale: corregge", x["media corregge"].sum(), "| nomi sbagliati detti", x["nome detto sbagliato"].sum(),
          "| sconosciuti con nome", u.sistema.notna().sum(), "/", len(u))
    late = (V["annuncio (s)"] - V["primo fotogramma giusto (s)"]).dropna()
    print("ritardo annuncio dopo il primo fotogramma giusto (s):", late.describe().round(2).to_dict())
