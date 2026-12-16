"""GeoVision Explorer - confronto con l'idea di TextInPlace (Tao et al., IROS 2025), dopo il test finale.

TextInPlace: (1) il ramo visivo recupera le K immagini più simili del database; (2) si leggono le scritte della
query e delle K immagini; (3) si riordinano le K immagini con  |T_query ∩ T_db| / |T_query|  (formula 9).

Qui lo stesso schema con i nostri pezzi. Ramo visivo = CLIP + DINOv2 centrati, gli stessi della nostra fusione
(il loro è BoQ, addestrato sui luoghi: è la differenza principale). Lettore = EasyOCR (il loro DPText-DETR + DiG).

  A  solo retrieval visivo                       (prima immagine del database -> il suo locale)
  B  TextInPlace: OCR della query contro OCR delle K immagini del database, uguaglianza esatta delle scritte
       B1 filtro a regole del paper (solo scritte con cifre)   B2 senza filtro
  C  NOSTRE VARIANTI, non presenti nel paper
       C1 parole e confronto approssimato (rapidfuzz >= 0.8)   C2 parole lette contro i nomi dei locali (score OCR)
  D  la nostra fusione adattiva, fotogramma per fotogramma (giorno: modello rifatto lasciando fuori il video)
  E  sistema completo: D + media su 5 fotogrammi + "locale sconosciuto"

Parametri fissati PRIMA di guardare i risultati: K = 10 immagini, soglia di somiglianza 0.8 (quella del progetto).
La tabella con altri K è solo informativa. Piazza Bologna (test finale) non viene mai letta.

Dati (zona 1): giorno = 400 fotogrammi etichettati, database = 39 foto (protocollo di addestramento della fusione);
sera = 299 fotogrammi/foto di locali noti + 49 di locali sconosciuti, database = foto + fotogrammi di giorno.

  python geovision_textinplace.py     -> results/textinplace/{tabella.csv, per_immagine.csv, esempi.jpg}
"""
from __future__ import annotations

import json
import unicodedata
import warnings

import numpy as np
import pandas as pd

import geovision_engine as ge
import geovision_hybrid as hy
from baseline_ocr import normalize

ROOT = ge.ROOT
OUT = ROOT / "results/textinplace"
K = 10
MIN_SIM = 0.8
SETS = {"giorno": "data/rome_test", "sera": "data/rome_night_test", "sera_sconosciuti": "data/rome_night_unknown"}


# ---- scritte --------------------------------------------------------------------------------------------
def load_ocr() -> dict:
    """[(testo, confidenza)] per immagine. Fotogrammi: cache del progetto (identici byte per byte ai file in data/);
    foto: lette qui con EasyOCR, stesse lingue e stessa versione."""
    frames = json.loads((ROOT / "results/open_world/cache/ocr.json").read_text())["items"]
    own = {}
    for f in ("ocr_riferimenti.json", "ocr_sera_mancanti.json"):
        own.update(json.loads((OUT / f).read_text())["items"])

    def get(key):
        if key in own:
            return [(t, c) for t, c, *_ in own[key]]
        name = key.split("/")[-1]
        return [(t, c) for t, c, *_ in frames[f"results/open_world/frames/{name.split('_t')[0]}/{name}"]]
    return get


def strings(ocr, digits_only=False) -> set:
    """Scritte come le dà il lettore (minima pulizia: minuscole, solo lettere e cifre). Filtro del paper: cifre."""
    out = set()
    for t, _ in ocr:
        s = "".join(ch for ch in unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode().lower()
                    if ch.isalnum())
        if s and (not digits_only or any(ch.isdigit() for ch in s)):
            out.add(s)
    return out


def words(ocr) -> set:
    return {w for t, _ in ocr for w in normalize(t)}


def exact_score(q: set, d: set) -> float:                    # formula (9) del paper
    return len(q & d) / len(q) if q else 0.0


def fuzzy_score(q: set, d: set) -> float:
    from rapidfuzz import fuzz
    return sum(any(fuzz.ratio(a, b) / 100 >= MIN_SIM for b in d) for a in q) / len(q) if q else 0.0


# ---- punteggi ---------------------------------------------------------------------------------------------
def compute():
    eng = ge.GeoVisionEngine(verbose=False)
    for st in (eng.clip_store, eng.dino_store):
        st.save = lambda: None                                # non tocca le cache della compagna
    assert not hy.verify_frozen()
    eng.fusion, eng.openset, _, problems = ge.load_models(eng.db, eng.cfg)
    assert not problems, problems
    db, cfg, get_ocr = eng.db, eng.cfg, load_ocr()
    inl = ge.InlierStore(cfg, eng.verifier, persist=False)
    saved = json.loads((ge.CACHE_DIR / "inliers_pairs.json").read_text())
    if saved.get("sig") == inl.sig:
        inl.pairs = dict(saved["pairs"])                      # copia in memoria: il file resta com'è
    db_text = {k: (strings(get_ocr(k)), strings(get_ocr(k), True), words(get_ocr(k))) for k in db.keys}
    rows, scores = [], {}
    for name, folder in SETS.items():
        from geovision_experiments import list_set
        keys, y = list_set(folder)
        day = name == "giorno"
        for video in dict.fromkeys(ge.video_of(k) or k for k in keys):
            idx = [i for i, k in enumerate(keys) if (ge.video_of(k) or k) == video]
            view = db.view(photos_only=True) if day else db.view(exclude_video=ge.video_of(keys[idx[0]]))
            qk = [keys[i] for i in idx]
            sc, sd = view.sims(eng.clip_store.get(qk), eng.dino_store.get(qk))
            Sc, Sd = view.per_poi(sc), view.per_poi(sd)
            for j, i in enumerate(idx):
                k, ocr = keys[i], get_ocr(keys[i])
                T = ge.ocr_vector(ocr, view.kw, view.idf, db.pois, cfg.ocr_min_sim)
                cands = ge.candidate_set(Sc[j], Sd[j], T, cfg.top_k)
                refs = {c: view.refs_for(sd[j], c, cfg.m_ref) for c in cands}
                inl.prefetch([(k, r) for c in cands for r in refs[c]])
                s = ge.ImageScores(k, Sc[j], Sd[j], T, cands, {c: inl.poi(k, db.pois[c], refs[c], False) for c in cands})
                scores[k] = s
                rows.append({"insieme": name, "key": k, "video": ge.video_of(k) or "", "vero": y[i],
                             "vis": sc[j] + sd[j], "vis_dino": sd[j], "db_keys": view.keys, "db_y": view.y,
                             "q": (strings(ocr), strings(ocr, True), words(ocr)), "T": T})
            for k in qk:
                eng.verifier._feat.pop(k, None)
        print(name, len(keys), flush=True)
    return eng, rows, scores, db_text


# ---- metodi -----------------------------------------------------------------------------------------------
def place_ranking(order, db_y) -> list:
    return list(dict.fromkeys(db_y[order]))


def rerank(r, text_score, k=K, base="vis"):
    order = np.argsort(-r[base], kind="stable")
    top, rest = order[:k], order[k:]
    s = np.array([text_score(r, r["db_keys"][i]) for i in top])
    top = top[np.argsort(-s, kind="stable")]                  # a parità di testo resta l'ordine visivo
    return place_ranking(np.concatenate([top, rest]), r["db_y"]), bool(s.max() > 0)


def methods(db_text, pois):
    return {
        "A  solo visivo (CLIP+DINOv2)": lambda r, k: (place_ranking(np.argsort(-r["vis"], kind="stable"), r["db_y"]), False),
        "A' solo visivo (DINOv2)": lambda r, k: (place_ranking(np.argsort(-r["vis_dino"], kind="stable"), r["db_y"]), False),
        "B1 TextInPlace, filtro cifre": lambda r, k: rerank(r, lambda r, d: exact_score(r["q"][1], db_text[d][1]), k),
        "B2 TextInPlace, senza filtro": lambda r, k: rerank(r, lambda r, d: exact_score(r["q"][0], db_text[d][0]), k),
        "C1 nostra: parole, approssimato": lambda r, k: rerank(r, lambda r, d: fuzzy_score(r["q"][2], db_text[d][2]), k),
        "C2 nostra: parole contro nomi": lambda r, k: rerank(r, lambda r, d, P=pois: r["T"][P.index(d.split("/")[-2])], k),
    }


def fusion_rankings(eng, rows, scores):
    """Fusione per fotogramma. Giorno: modello riaddestrato lasciando fuori ogni video (è il suo insieme di
    addestramento); sera: il modello congelato, che la sera non l'ha mai vista."""
    from geovision_experiments import stack_rows
    db, use = eng.db, eng.fusion.use
    day = [r for r in rows if r["insieme"] == "giorno"]
    S = [scores[r["key"]] for r in day]
    y_idx = np.array([db.pois.index(r["vero"]) for r in day])
    vids = np.array([r["video"] for r in day])
    X, q, _, t = stack_rows(S, use, y_idx)
    model = {v: ge.new_classifier().fit(X[vids[q] != v], t[vids[q] != v]) for v in np.unique(vids)}
    out = {}
    for r in rows:
        s = scores[r["key"]]
        if r["insieme"] == "giorno":
            p = np.zeros(len(db.pois)); p[s.cands] = model[r["video"]].predict_proba(ge.fusion_rows(s, use))[:, 1]
        else:
            p = eng.fusion.prob_vector(s)
        out[r["key"]] = p
    return out


def full_system(eng, rows, scores, P):
    """E: media su 5 fotogrammi (per video, in ordine di tempo) + open-set; None = 'locale sconosciuto'."""
    out = {}
    for name in SETS:
        R = [r for r in rows if r["insieme"] == name]
        for v in dict.fromkeys(r["video"] or r["key"] for r in R):
            seq = sorted([r for r in R if (r["video"] or r["key"]) == v], key=lambda r: ge.time_of(r["key"]))
            st = ge.TemporalState(eng.cfg.n_temporal)
            for r in seq:
                Pn, Pr, c = st.push(P[r["key"]])
                pk = eng.openset.p_known(ge.openset_vector(scores[r["key"]], Pn, Pr, c, st.choices))[0]
                out[r["key"]] = eng.db.pois[c] if pk >= eng.openset.threshold else None
    return out


def evaluate(rows, rank, links):
    same = lambda a, b: a == b or hy.entity_of_poi(a, links) == hy.entity_of_poi(b, links)
    res = []
    for r in rows:
        places, used = rank(r)
        known = r["insieme"] != "sera_sconosciuti"
        res.append({"key": r["key"], "insieme": r["insieme"], "scelto": places[0] if places else None,
                    "top1": known and bool(places) and same(places[0], r["vero"]),
                    "top5": known and any(same(p, r["vero"]) for p in places[:5]), "testo_usato": used})
    return pd.DataFrame(res)


def figure(rows, per, names, path, db_text):
    """Esempi: il testo corregge il visivo / il testo rovina il visivo (B2 e C1), sera."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    R = {r["key"]: r for r in rows}
    A, cases = per["A  solo visivo (CLIP+DINOv2)"].set_index("key"), []
    for m, tag in (("B2 TextInPlace, senza filtro", "TextInPlace"), ("C1 nostra: parole, approssimato", "variante C1")):
        X = per[m].set_index("key")
        night = [k for k in X.index if R[k]["insieme"] == "sera"]
        for good, label in ((True, "il testo CORREGGE"), (False, "il testo SBAGLIA")):
            pick = [k for k in night if X.top1[k] == good and A.top1[k] != good]
            n, seen = len(pick), set()
            pick = [k for k in pick if not (R[k]["video"] in seen or seen.add(R[k]["video"]))]
            if pick:
                cases.append((pick[len(pick) // 2], m, f"{tag}: {label}\n({n} immagini su {len(night)})"))
    fig, ax = plt.subplots(len(cases), 3, figsize=(12, 3.3 * len(cases)))
    for row, (k, m, title) in zip(np.atleast_2d(ax), cases):
        r = R[k]
        vis = r["db_keys"][int(np.argmax(r["vis"]))]
        top = np.argsort(-r["vis"], kind="stable")[:K]
        txt = per[m].set_index("key").scelto[k]
        f = (lambda d: exact_score(r["q"][0], db_text[d][0])) if m.startswith("B") else \
            (lambda d: fuzzy_score(r["q"][2], db_text[d][2]))
        sc = np.array([f(r["db_keys"][i]) for i in top])
        best = r["db_keys"][top[int(np.argmax(sc))]]           # l'immagine che ha vinto il riordino
        assert r["db_y"][top[int(np.argmax(sc))]] == txt
        q = ", ".join(sorted(r["q"][0] if m.startswith("B") else r["q"][2])[:6]) or "(niente)"
        if m.startswith("B"):
            common = sorted(r["q"][0] & db_text[best][0])
        else:
            from rapidfuzz import fuzz
            common = sorted(f"{a}~{b}" for a in r["q"][2] for b in db_text[best][2] if fuzz.ratio(a, b) / 100 >= MIN_SIM)
        for a, img, cap in ((row[0], k, f"query - vero: {names.get(r['vero'], r['vero'])}\nletto: {q}"),
                            (row[1], vis, f"solo visivo: {names.get(r['db_y'][int(np.argmax(r['vis']))])}"),
                            (row[2], best, f"dopo il testo: {names.get(txt, txt)}\nin comune: {', '.join(common[:4]) or '-'}")):
            a.imshow(Image.open(ge.abs_of(img)).convert("RGB")); a.set_xticks([]); a.set_yticks([])
            a.set_title(cap, fontsize=8)
        row[0].set_ylabel(title, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def branches(rows, db_text, pois, links):
    """Stesso confronto cambiando SOLO il ramo visivo: i nostri CLIP/DINOv2 contro BoQ e SALAD ufficiali
    (similarità coseno dei descrittori, come negli articoli). Testo, K e dati restano identici."""
    import geovision_vpr as gv
    keys = list(dict.fromkeys([r["key"] for r in rows] + [k for r in rows for k in r["db_keys"]]))
    for name in gv.MODELS:
        D = gv.descriptors(name, keys)
        for r in rows:
            r[f"vis_{name}"] = np.stack([D[k] for k in r["db_keys"]]) @ D[r["key"]]
    score = {"B1 TextInPlace, filtro cifre": lambda r, d: exact_score(r["q"][1], db_text[d][1]),
             "B2 TextInPlace, senza filtro": lambda r, d: exact_score(r["q"][0], db_text[d][0]),
             "C1 nostra: parole, approssimato": lambda r, d: fuzzy_score(r["q"][2], db_text[d][2]),
             "C2 nostra: parole contro nomi": lambda r, d: r["T"][pois.index(d.split("/")[-2])]}
    out = []
    for base, label in [("vis", "CLIP + DINOv2 (nostri)"), ("vis_dino", "solo DINOv2 (nostro)")] + \
            [(f"vis_{n}", v[0] + " (ufficiale)") for n, v in gv.MODELS.items()]:
        ms = {"A  solo visivo": lambda r: (place_ranking(np.argsort(-r[base], kind="stable"), r["db_y"]), False)}
        ms.update({m: (lambda r, f=f: rerank(r, f, K, base)) for m, f in score.items()})
        for m, f in ms.items():
            d = evaluate(rows, f, links)
            row = {"ramo visivo": label, "metodo": m}
            for s in ("giorno", "sera"):
                row[f"{s} R@1"] = round(100 * d[d.insieme == s].top1.mean(), 1)
                row[f"{s} R@5"] = round(100 * d[d.insieme == s].top5.mean(), 1)
            out.append(row)
    T = pd.DataFrame(out)
    T.to_csv(OUT / "tabella_rami_visivi.csv", index=False)
    print("\nRamo visivo diverso, stesso testo (R@1 / R@5 per fotogramma)\n", T.to_string(index=False))


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); pd.set_option("display.width", 220, "display.max_columns", 20)
    eng, rows, scores, db_text = compute()
    links, names = hy.poi_links(), ge.load_names(eng.cfg)
    M = methods(db_text, eng.db.pois)
    P = fusion_rankings(eng, rows, scores)
    E = full_system(eng, rows, scores, P)
    per = {m: evaluate(rows, lambda r, f=f: f(r, K), links) for m, f in M.items()}
    per["D  nostra fusione adattiva"] = evaluate(
        rows, lambda r: (list(np.array(eng.db.pois)[np.lexsort((-r["T"], -P[r["key"]]))]), False), links)
    sysd = evaluate(rows, lambda r: ([E[r["key"]]] if E[r["key"]] else [], False), links)
    tab = []
    for m, d in list(per.items()) + [("E  sistema (fusione + media + sconosciuto)", sysd)]:
        row = {"metodo": m}
        for s in ("giorno", "sera"):
            x = d[d.insieme == s]
            row[f"{s} R@1"] = round(100 * x.top1.mean(), 1)
            row[f"{s} R@5"] = round(100 * x.top5.mean(), 1) if not m.startswith("E") else None
        u = d[d.insieme == "sera_sconosciuti"]
        x = d[d.insieme == "sera"]
        row["sera: nome sbagliato (%)"] = round(100 * (x.scelto.notna() & ~x.top1).mean(), 1)
        row["sconosciuti: nome detto (%)"] = round(100 * u.scelto.notna().mean(), 1)
        row["testo usato (%)"] = round(100 * d[d.insieme != "sera_sconosciuti"].testo_usato.mean(), 1)
        tab.append(row)
    tab = pd.DataFrame(tab)
    OUT.mkdir(parents=True, exist_ok=True)
    tab.to_csv(OUT / "tabella.csv", index=False)
    pd.concat([d.assign(metodo=m) for m, d in per.items()]).to_csv(OUT / "per_immagine.csv", index=False)
    print(tab.to_string(index=False))
    print("\nSolo informativo (non usato per scegliere K): R@1 di sera al variare di K")
    for m in ("B2 TextInPlace, senza filtro", "C1 nostra: parole, approssimato", "C2 nostra: parole contro nomi"):
        print(f"  {m:34s}", {k: round(100 * evaluate([r for r in rows if r['insieme'] == 'sera'],
                                                       lambda r, k=k: M[m](r, k), links).top1.mean(), 1)
                                for k in (5, 10, 20, 50)})
    figure(rows, per, names, OUT / "esempi.jpg", db_text)
    branches(rows, db_text, eng.db.pois, links)
    print("scritto", (OUT / "tabella.csv").relative_to(ROOT), "e esempi.jpg")
