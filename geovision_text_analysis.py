"""GeoVision Explorer - fase C: quando il testo (query contro riferimento) aiuta davvero il riconoscimento visivo?

Parte da geovision_textinplace.py (non modificato): stesse immagini, stesso ramo visivo CLIP+DINOv2, stessi K = 10
candidati, stesso criterio di giusto/sbagliato. Cambia solo COME si confrontano le scritte.

  1. fedeltà alla formula (9) del paper  Score = |T_query ∩ T_db| / |T_query|
  2. prova fattoriale: unità (scritta intera / parola) x confronto (esatto / approssimato) x filtro
       nessuno | cifre (regola del paper) | distintive = via le parole che nel DATABASE compaiono su più di un locale
       (stessa idea del paper, "togli il testo che si ripete", ma adatta a una strada; il test non viene guardato)
  3. quali parole fanno correggere o sbagliare    4. che cosa succede se manca il testo
  5. complementarità: il testo sa cose che il visivo non sa?   6. tabella finale con le differenze di protocollo

Giorno e sera sono dati di sviluppo già visti: la prova 2 è esplorativa, non sceglie un nuovo metodo.

  python geovision_text_analysis.py   -> results/testo_riferimenti/*.csv
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

import geovision_hybrid as hy
import geovision_openworld as ow
import geovision_text_ocr as gto
import geovision_textinplace as gt
from geovision_errors import sign_words
from geovision_errors_data import base

OUT = gto.OUT
SETS = ("giorno", "sera")


class Text:
    def __init__(self, b):
        self.b, get = b, gto.load_ocr()
        self.ocr = {k: get(k) for k in b["db_keys"]}
        self.words = sign_words(b)
        self.units = {"scritta intera": {k: gt.strings(v) for k, v in self.ocr.items()},
                      "parola": {k: gt.words(v) for k, v in self.ocr.items()}}
        self._df = {}

    def same(self, a, c):
        return a == c or hy.entity_of_poi(a, self.b["links"]) == hy.entity_of_poi(c, self.b["links"])

    def shared(self, r, unit) -> set:
        """Scritte che nel database visibile a questa query stanno sulle immagini di più di un locale."""
        key = (unit, r["insieme"], r["video"])
        if key not in self._df:
            df = {}
            for k, y in zip(r["db_keys"], r["db_y"]):
                for w in self.units[unit][k]:
                    df.setdefault(w, set()).add(y)
            self._df[key] = {w for w, s in df.items() if len(s) > 1}
        return self._df[key]

    def query(self, r, unit, filt) -> set:
        q = r["q"][0] if unit == "scritta intera" else r["q"][2]
        if filt == "cifre":
            return {w for w in q if any(c.isdigit() for c in w)}
        if filt == "distintive":
            s = self.shared(r, unit)
            return {w for w in q if w not in s and w not in ow.GENERIC and len(w) >= 3}
        return q

    def score(self, unit, match, filt):
        f = gt.exact_score if match == "esatto" else gt.fuzzy_score
        return lambda r, d: f(self.query(r, unit, filt), self.units[unit][d])


def outcome(T, rows, fn, k=gt.K):
    """(giusto?, testo usato?, locale scelto) per ogni immagine nota."""
    res = []
    for r in rows:
        ranking, used = gt.rerank(r, fn, k)
        res.append((T.same(ranking[0], r["vero"]), used, ranking[0]))
    return np.array([x[0] for x in res]), np.array([x[1] for x in res]), [x[2] for x in res]


def boot(diff, vids, n=4000):
    rng, vs = np.random.default_rng(0), np.unique(vids)
    g = {v: diff[vids == v] for v in vs}
    m = [np.concatenate([g[v] for v in rng.choice(vs, len(vs))]).mean() for _ in range(n)]
    return "[{:+.1f}; {:+.1f}]".format(*(100 * np.quantile(m, [.025, .975])))


def winners(T, r, unit, match, filt, shop):
    """Parole che hanno fatto vincere `shop`: coppie (letta nella query, letta nel riferimento vincente)."""
    fn, top = T.score(unit, match, filt), np.argsort(-r["vis"], kind="stable")[:gt.K]
    s = np.array([fn(r, r["db_keys"][i]) for i in top])
    ref = T.units[unit][r["db_keys"][top[int(np.argmax(s))]]]
    q = T.query(r, unit, filt)
    return [(a, a) for a in q & ref] if match == "esatto" else \
        [(a, c) for a in q for c in ref if fuzz.ratio(a, c) / 100 >= gt.MIN_SIM]


def kind(T, w, shop):
    dist, gen = T.words[shop]
    if any(fuzz.ratio(w, x) >= 80 for x in dist):
        return "nome del locale"
    if w in ow.GENERIC or any(fuzz.ratio(w, x) >= 80 for x in gen):
        return "parola generica"
    if any(c.isdigit() for c in w):
        return "contiene cifre"
    return "1-2 lettere" if len(w) <= 2 else "altra scritta"


if __name__ == "__main__":
    pd.set_option("display.width", 240, "display.max_columns", 30)
    b = base(); T = Text(b); pois = b["pois"]
    R = {s: [r for r in b["rows"] if r["insieme"] == s] for s in SETS}
    vids = {s: np.array([r["video"] or r["key"] for r in R[s]]) for s in SETS}
    A = {s: np.array([T.same(r["db_y"][int(np.argmax(r["vis"]))], r["vero"]) for r in R[s]]) for s in SETS}
    tabs = {}

    # 1. la formula, su esempi calcolabili a mano
    assert gt.exact_score({"506", "5f"}, {"506"}) == 0.5 and gt.exact_score({"113"}, {"113", "3"}) == 1.0
    assert gt.exact_score(set(), {"113"}) == 0.0 and gt.strings([("B1c - 101", 1)]) == {"b1c101"}

    # 2. prova fattoriale + K
    rows = []
    for unit, match, filt in itertools.product(("scritta intera", "parola"), ("esatto", "approssimato"), ("nessuno", "cifre", "distintive")):
        row = {"unità": unit, "confronto": match, "filtro": filt}
        for s in SETS:
            ok, used, _ = outcome(T, R[s], T.score(unit, match, filt))
            row |= {f"{s} R@1 %": round(100 * ok.mean(), 1), f"{s} usato %": round(100 * used.mean(), 1),
                    f"{s} corregge": int((ok & ~A[s]).sum()), f"{s} peggiora": int((~ok & A[s]).sum()),
                    f"{s} IC95 differenza": boot(ok.astype(float) - A[s], vids[s])}
        rows.append(row)
    tabs["fattoriale"] = pd.DataFrame(rows)
    tabs["K"] = pd.DataFrame([{"variante": n, "K immagini": k, **{f"{s} R@1 %": round(100 * outcome(T, R[s], T.score(*v), k)[0].mean(), 1) for s in SETS}}
                              for n, v in {"formula del paper, senza filtro": ("scritta intera", "esatto", "nessuno"),
                                           "parole approssimate (C1)": ("parola", "approssimato", "nessuno")}.items() for k in (5, 10, 20, 50, 100)])

    # 3. quali parole decidono
    rows = []
    for n, v in {"B2 formula del paper": ("scritta intera", "esatto", "nessuno"), "C1 parole approssimate": ("parola", "approssimato", "nessuno")}.items():
        for s in SETS:
            ok, used, shop = outcome(T, R[s], T.score(*v))
            for i, r in enumerate(R[s]):
                if ok[i] != A[s][i]:
                    w = winners(T, r, *v, shop[i])
                    ks = [kind(T, a, shop[i]) for a, _ in w]
                    best = next((k for k in ("nome del locale", "parola generica", "contiene cifre", "altra scritta", "1-2 lettere") if k in ks), "-")
                    rows.append({"metodo": n, "insieme": s, "effetto": "corregge" if ok[i] else "peggiora", "key": r["key"], "video": r["video"],
                                 "vero": r["vero"], "scelto": shop[i], "prova più forte": best, "parole": ", ".join(f"{a}~{c}" if a != c else a for a, c in sorted(w)[:6])})
    W = pd.DataFrame(rows); W.to_csv(OUT / "cambi_per_parola.csv", index=False)
    tabs["parole"] = W.groupby(["metodo", "insieme", "effetto", "prova più forte"]).agg(immagini=("key", "size"), video=("video", "nunique")).reset_index()

    # 4. testo mancante
    rows = []
    for s in SETS:
        ok = {n: outcome(T, R[s], T.score(*v))[0] for n, v in {"B2": ("scritta intera", "esatto", "nessuno"), "C1": ("parola", "approssimato", "nessuno")}.items()}
        def state(r):
            top = [r["db_keys"][i] for i in np.argsort(-r["vis"], kind="stable")[:gt.K]]
            right = [d for d in top if T.same(d.split("/")[-2], r["vero"])]
            if not r["q"][2]:
                return "a. query senza parole"
            if not right:
                return "b. nessuna foto giusta tra le 10"
            if not any(T.units["parola"][d] for d in right):
                return "c. riferimento giusto senza parole"
            f = T.score("parola", "approssimato", "nessuno")
            return "e. almeno una parola in comune col giusto" if max(f(r, d) for d in right) > 0 else "d. parole in entrambi, nessuna in comune"
        st = np.array([state(r) for r in R[s]])
        for k in np.unique(st):
            m = st == k
            rows.append({"insieme": s, "situazione": k, "immagini": m.sum(), "%": round(100 * m.mean(), 1), "visivo R@1 %": round(100 * A[s][m].mean(), 1),
                         **{f"{n} R@1 %": round(100 * o[m].mean(), 1) for n, o in ok.items()}})
    tabs["testo_mancante"] = pd.DataFrame(rows)

    # 5. complementarità (il testo da solo: riordina TUTTO il database; zero = tace)
    rows = []
    for s in SETS:
        D = np.array([T.same(pois[int(b["P"][r["key"]].argmax())], r["vero"]) for r in R[s]])
        for n, f in {"testo contro riferimenti (parole approssimate)": T.score("parola", "approssimato", "nessuno"),
                     "testo contro nomi dei locali": lambda r, d: r["T"][pois.index(d.split("/")[-2])]}.items():
            ok, used = [], []
            for r in R[s]:
                sc = np.array([f(r, d) for d in r["db_keys"]]); used.append(sc.max() > 0)
                best = {y for y, x in zip(r["db_y"], sc) if x == sc.max()}
                ok.append(sc.max() > 0 and len(best) == 1 and T.same(best.pop(), r["vero"]))
            ok, used, a = np.array(ok), np.array(used), A[s]
            rows.append({"insieme": s, "testo da solo": n, "parla su %": round(100 * used.mean(), 1), "giusto quando parla %": round(100 * ok[used].mean(), 1),
                         "entrambi giusti": (a & ok).sum(), "solo visivo": (a & ~ok).sum(), "solo testo": (~a & ok).sum(), "nessuno dei due": (~a & ~ok).sum(),
                         "tetto (almeno uno giusto) %": round(100 * (a | ok).mean(), 1), "visivo %": round(100 * a.mean(), 1), "fusione adattiva %": round(100 * D.mean(), 1),
                         "'solo testo' recuperati dalla fusione": f"{(~a & ok & D).sum()}/{(~a & ok).sum()}"})
    tabs["complementarita"] = pd.DataFrame(rows)

    # 6. tabella finale (BoQ: numeri già misurati dalle compagne, i pesi non sono su questo computer)
    old, vis = pd.read_csv(gt.OUT / "tabella.csv").set_index("metodo"), pd.read_csv(gt.OUT / "tabella_rami_visivi.csv")
    pub = lambda p: next(old.loc[m] for m in old.index if m.startswith(p))
    ref, fus = vis[vis["ramo visivo"].str.startswith("BoQ DINOv2")].set_index("metodo") if vis["ramo visivo"].str.startswith("BoQ DINOv2").any() else None, None
    rows = []
    for n, v, p, note in [("A visivo CLIP+DINOv2", None, "A  ", "nessun testo"),
                          ("B1 TextInPlace, filtro cifre", ("scritta intera", "esatto", "cifre"), "B1", "formula e filtro del paper; lettore, ramo visivo e K diversi"),
                          ("B2 TextInPlace, senza filtro", ("scritta intera", "esatto", "nessuno"), "B2", "formula del paper, filtro tolto"),
                          ("C1 parole approssimate", ("parola", "approssimato", "nessuno"), "C1", "nostra variante, stesse informazioni di B"),
                          ("C2 parole contro nomi", None, "C2", "usa i NOMI scritti a mano (informazione in più)"),
                          ("D fusione adattiva", None, "D ", "addestrata sul giorno (giorno = LOVO); usa nomi e SIFT")]:
        row = {"metodo": n}
        for s in SETS:
            ok = A[s] if n[0] == "A" else outcome(T, R[s], T.score(*v))[0] if v else \
                outcome(T, R[s], lambda r, d: r["T"][pois.index(d.split("/")[-2])])[0] if n[:2] == "C2" else \
                np.array([T.same(pois[int(b["P"][r["key"]].argmax())], r["vero"]) for r in R[s]])
            row |= {f"{s} R@1 % (qui)": round(100 * ok.mean(), 1), f"{s} R@1 % (compagne)": pub(p)[f"{s} R@1"], f"{s} IC95 contro A": boot(ok.astype(float) - A[s], vids[s])}
        rows.append(row | {"nota di protocollo": note})
    tabs["confronto_metodi"] = pd.DataFrame(rows)
    for n, t in tabs.items():
        t.to_csv(OUT / f"{n}.csv", index=False)
        print(f"\n== {n}\n{t.to_string(index=False)}")
    print(W[W.insieme == "sera"].drop(columns=["insieme"]).to_string(index=False))
    print(vis.to_string(index=False))
