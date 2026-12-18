"""GeoVision Explorer - fase D: ORB al posto di SIFT nella verifica geometrica (esperimento separato).

Cambia UNA cosa: punti e descrittori locali. Restano uguali immagini, candidati, riferimenti (i 3 più simili per
DINOv2), grigi a 1024 px, 2000 punti al massimo, 2 vicini più prossimi + test del rapporto, almeno 8 coppie,
omografia RANSAC a 5 px, punteggio = numero di inlier.

  SIFT  punti = estremi della differenza di gaussiane; descrittore = 128 numeri reali  -> distanza euclidea (L2)
  ORB   punti = angoli FAST su una piramide;            descrittore = 256 bit (BRIEF)   -> distanza di Hamming

Rapporto del test: prima 0,75 per tutti e due (parametro congelato di SIFT); poi ogni metodo con il SUO rapporto migliore,
scelto SOLO sul giorno (la sera serve solo a misurare). Il sistema congelato non viene toccato: la fusione di prova si
riaddestra sul giorno con lo stesso codice e non viene salvata. Piazza Bologna non viene letta.

  python geovision_orb.py   -> results/orb_sift/*.csv
"""
from __future__ import annotations

import pickle
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import geovision_engine as ge
import geovision_hybrid as hy
from geovision_errors_data import base
from geovision_experiments import lovo_accuracy, stack_rows

OUT = ge.ROOT / "results" / "orb_sift"
CFG = ge.Config()
RATIOS = (0.65, 0.70, 0.75, 0.80, 0.85, 0.90)
NORM = {"SIFT": cv2.NORM_L2, "ORB": cv2.NORM_HAMMING}


def gray(key):
    g = cv2.imread(str(ge.abs_of(key)), cv2.IMREAD_GRAYSCALE)
    s = CFG.sift_side / max(g.shape)
    return cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else g


def features(method, g):
    det = cv2.SIFT_create(nfeatures=CFG.sift_features) if method == "SIFT" else cv2.ORB_create(nfeatures=CFG.sift_features)
    kp, desc = det.detectAndCompute(g, None)
    return (np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)), desc


def match(method, fa, fb, ratios) -> list:
    """[(coppie valide, inlier)] per ogni rapporto: stessi passi di SiftVerifier.verify."""
    (pa, da), (pb, db) = fa, fb
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return [(0, 0)] * len(ratios)
    knn = [x for x in cv2.BFMatcher(NORM[method]).knnMatch(da, db, k=2) if len(x) == 2]
    out = []
    for r in ratios:
        m = [a for a, b in knn if a.distance < r * b.distance]
        n = 0
        if len(m) >= CFG.min_matches:
            A, B = np.float32([pa[x.queryIdx] for x in m]), np.float32([pb[x.trainIdx] for x in m])
            _, mask = cv2.findHomography(A, B, cv2.RANSAC, CFG.ransac_px)
            n = int(mask.sum()) if mask is not None else 0
        out.append((len(m), n))
    return out


def jobs(b):
    """Le stesse coppie del sistema: ogni candidato con i suoi 3 riferimenti più simili per DINOv2."""
    out = []
    for r in b["rows"]:
        for c in b["scores"][r["key"]].cands:
            ix = np.where(r["db_y"] == b["pois"][c])[0]
            for j in ix[np.argsort(-r["vis_dino"][ix])[:CFG.m_ref]]:
                out.append((r["key"], c, r["db_keys"][j]))
    return out


def run(b) -> dict:
    f = OUT / "cache" / "coppie.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    J = jobs(b)
    keys = list(dict.fromkeys([k for q, _, r in J for k in (q, r)]))
    out = {"coppie": J, "punti": {}, "esiti": {}}
    with ThreadPoolExecutor(CFG.threads) as ex:
        for m in NORM:
            F = dict(zip(keys, ex.map(lambda k: features(m, gray(k)), keys)))
            out["punti"][m] = {k: len(v[0]) for k, v in F.items()}
            t0 = time.time()
            out["esiti"][m] = np.array(list(ex.map(lambda j: match(m, F[j[0]], F[j[2]], RATIOS), J)))
            print(m, len(J), "coppie in", round(time.time() - t0), "s", flush=True)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(out))
    return out


def candidates(b, res) -> pd.DataFrame:
    """Una riga per (immagine, candidato): coppie valide e inlier = massimo sui riferimenti."""
    info = {r["key"]: r for r in b["rows"]}
    same = lambda a, c: a == c or hy.entity_of_poi(a, b["links"]) == hy.entity_of_poi(c, b["links"])
    d = pd.DataFrame([{"key": q, "c": c, "insieme": info[q]["insieme"], "video": info[q]["video"] or q,
                       "giusto": info[q]["insieme"] != "sera_sconosciuti" and same(b["pois"][c], info[q]["vero"])}
                      for q, c, _ in res["coppie"]])
    for m in NORM:
        for i, r in enumerate(RATIOS):
            d[f"coppie {m} {r}"], d[f"inlier {m} {r}"] = res["esiti"][m][:, i, 0], res["esiti"][m][:, i, 1]
    return d.groupby(["insieme", "video", "key", "c", "giusto"], as_index=False).max()


def separation(d, m, r, ins) -> dict:
    x = d[d.insieme == ins]
    s = x[f"inlier {m} {r}"]
    ok, no = s[x.giusto], s[~x.giusto]
    thr = np.quantile(no, 0.99)
    per = x.assign(s=s).sort_values("s", ascending=False, kind="stable").groupby("key").agg(top=("s", "max"), hit=("giusto", "first"))
    return {"insieme": ins, "metodo": m, "rapporto": r, "coppie valide: giusto (mediana)": x[f"coppie {m} {r}"][x.giusto].median(),
            "coppie valide: sbagliato (mediana)": x[f"coppie {m} {r}"][~x.giusto].median(),
            "inlier giusto (mediana)": ok.median(), "inlier sbagliato (mediana)": no.median(),
            "AUC": round(roc_auc_score(x.giusto, s), 3), "giusti sopra il 99% degli sbagliati (%)": round(100 * (ok > thr).mean(), 1),
            "solo geometria: primo giusto (%)": round(100 * (per.hit & (per.top > 0)).mean(), 1)}


def fusion_test(b, d, m, r):
    """Fusione rifatta da zero (giorno) con gli inlier di m; None = senza geometria. -> LOVO giorno, esiti di sera."""
    use, pois = ("clip", "dino"), b["pois"]
    inl = {} if m is None else {(k, c): n for k, c, n in zip(d.key, d.c, d[f"inlier {m} {r}"])}
    S = {k: ge.ImageScores(k, s.sc, s.sd, s.t, s.cands, {c: inl.get((k, c), 0) for c in s.cands}) for k, s in b["scores"].items()}
    day, night = ([x for x in b["rows"] if x["insieme"] == i] for i in ("giorno", "sera"))
    y = np.array([pois.index(x["vero"]) for x in day])
    lovo = lovo_accuracy([S[x["key"]] for x in day], y, np.array([x["video"] for x in day]), use)
    X, _, _, t = stack_rows([S[x["key"]] for x in day], use, y)
    F = ge.FusionModel(ge.new_classifier().fit(X, t), use, pois)
    same = lambda a, c: a == c or hy.entity_of_poi(a, b["links"]) == hy.entity_of_poi(c, b["links"])
    ok = np.array([same(pois[int(F.prob_vector(S[x["key"]]).argmax())], x["vero"]) for x in night])
    return lovo, ok, float(F.pipe[-1].coef_[0][4])


def timing(b, n_img=40, n_pairs=150):
    rng = np.random.default_rng(0)
    J = jobs(b)
    J = [J[i] for i in rng.choice(len(J), n_pairs, replace=False)]
    keys = list(dict.fromkeys(k for q, _, r in J for k in (q, r)))[:n_img]
    G, rows = {k: gray(k) for k in dict.fromkeys(k for q, _, r in J for k in (q, r))}, []
    for m in NORM:
        features(m, G[keys[0]])
        t0 = time.perf_counter(); [features(m, G[k]) for k in keys]; t1 = time.perf_counter()
        F = {k: features(m, g) for k, g in G.items()}
        t2 = time.perf_counter(); [match(m, F[q], F[r], (CFG.ratio,)) for q, _, r in J]; t3 = time.perf_counter()
        size = np.mean([f[1].nbytes for f in F.values() if f[1] is not None]) / 1024
        a, p = 1000 * (t1 - t0) / len(keys), 1000 * (t3 - t2) / len(J)
        rows.append({"metodo": m, "punti+descrittori (ms/immagine)": round(a, 1), "confronto+RANSAC (ms/coppia)": round(p, 1),
                     "per fotogramma, 21 coppie (ms)": round(a + 21 * p), "descrittori (KB/immagine)": round(size)})
    return pd.DataFrame(rows)


def video_bootstrap(diff, videos, n=4000):
    """IC 95% della differenza media, ricampionando i VIDEO (i fotogrammi di un video non sono indipendenti)."""
    rng, vs = np.random.default_rng(0), np.unique(videos)
    g = {v: diff[videos == v] for v in vs}
    m = [np.concatenate([g[v] for v in rng.choice(vs, len(vs))]).mean() for _ in range(n)]
    return np.quantile(m, [.025, .975])


def auc_bootstrap(d, ins, m1="inlier SIFT 0.75", m2="inlier ORB 0.75", n=2000):
    """AUC(SIFT) - AUC(ORB) con IC 95%, ricampionando i video."""
    x = d[d.insieme == ins]
    g, rng = {v: t for v, t in x.groupby("video")}, np.random.default_rng(0)
    diff = lambda t: roc_auc_score(t.giusto, t[m1]) - roc_auc_score(t.giusto, t[m2])
    q = np.quantile([diff(pd.concat([g[v] for v in rng.choice(list(g), len(g))])) for _ in range(n)], [.025, .975])
    return {"insieme": ins, "AUC SIFT - AUC ORB": round(diff(x), 3), "IC95": f"[{q[0]:.3f}; {q[1]:.3f}]"}


if __name__ == "__main__":
    pd.set_option("display.width", 230, "display.max_columns", 30)
    b = base()
    OUT.mkdir(parents=True, exist_ok=True)
    res = run(b)
    d = candidates(b, res)
    old = {(k, c): n for k, s in b["scores"].items() for c, n in s.inl.items()}
    new = {(k, c): n for k, c, n in zip(d.key, d.c, d["inlier SIFT 0.75"])}
    print("controllo: inlier SIFT diversi da quelli del sistema:", sum(old[k] != new[k] for k in old), "su", len(old))
    d.to_csv(OUT / "per_candidato.csv", index=False)

    sets = {r["key"]: r["insieme"] for r in b["rows"]}
    P = pd.DataFrame([{"metodo": m, "insieme": sets.get(k, "foto di riferimento"), "punti": n}
                      for m in NORM for k, n in res["punti"][m].items()])
    P = P.groupby(["insieme", "metodo"]).punti.agg(["median", "min", lambda x: round(100 * (x >= 1990).mean())]).reset_index()
    P.columns = ["insieme", "metodo", "punti (mediana)", "punti (minimo)", "immagini al tetto di 2000 (%)"]
    T = pd.DataFrame([separation(d, m, r, i) for i in ("giorno", "sera") for m in NORM for r in RATIOS])
    best = {m: T[(T.insieme == "giorno") & (T.metodo == m)].set_index("rapporto").AUC.idxmax() for m in NORM}
    print("rapporto scelto sul giorno:", best)
    sel = T[[r.rapporto in (0.75, best[r.metodo]) for r in T.itertuples()]]
    night = [x for x in b["rows"] if x["insieme"] == "sera"]
    vids, rows, oks = np.array([x["video"] or x["key"] for x in night]), [], {}
    for name, m, r in [("senza geometria", None, None), ("SIFT 0.75 (come il sistema)", "SIFT", .75), ("ORB 0.75", "ORB", .75),
                       (f"SIFT {best['SIFT']} (scelto di giorno)", "SIFT", best["SIFT"]), (f"ORB {best['ORB']} (scelto di giorno)", "ORB", best["ORB"])]:
        lovo, ok, w = fusion_test(b, d, m, r)
        oks[name] = ok.astype(float)
        ref = oks.get("SIFT 0.75 (come il sistema)", oks[name])
        lo, hi = video_bootstrap(oks[name] - ref, vids)
        rows.append({"fusione con": name, "giorno LOVO %": round(100 * lovo, 1), "sera R@1 %": round(100 * ok.mean(), 1),
                     "peso della geometria": round(w, 2), "corrette in più di SIFT": int(((oks[name] > ref)).sum()),
                     "perse rispetto a SIFT": int((oks[name] < ref).sum()), "IC95 differenza (punti)": f"[{100*lo:.1f}; {100*hi:.1f}]"})
    rows[0] = {**rows[0], "corrette in più di SIFT": int((oks["senza geometria"] > oks["SIFT 0.75 (come il sistema)"]).sum()),
               "perse rispetto a SIFT": int((oks["senza geometria"] < oks["SIFT 0.75 (come il sistema)"]).sum()),
               "IC95 differenza (punti)": "[{:.1f}; {:.1f}]".format(*(100 * video_bootstrap(
                   oks["senza geometria"] - oks["SIFT 0.75 (come il sistema)"], vids)))}
    U = pd.DataFrame([{"metodo": f"{m} {r}", "sconosciuti: inlier massimo, mediana": g[f"inlier {m} {r}"].groupby(g.key).max().median(),
                       "noti di sera: inlier massimo, mediana": h[f"inlier {m} {r}"].groupby(h.key).max().median(),
                       "AUC noto/sconosciuto": round(roc_auc_score(np.r_[np.ones(h.key.nunique()), np.zeros(g.key.nunique())],
                                                     np.r_[h[f"inlier {m} {r}"].groupby(h.key).max(), g[f"inlier {m} {r}"].groupby(g.key).max()]), 3)}
                      for g, h in [(d[d.insieme == "sera_sconosciuti"], d[d.insieme == "sera"])]
                      for m in NORM for r in dict.fromkeys((.75, best[m]))])
    for n, t in {"punti": P, "separazione": T, "separazione_scelti": sel, "fusione": pd.DataFrame(rows), "sconosciuti": U,
                 "differenza_auc": pd.DataFrame([auc_bootstrap(d, i) for i in ("giorno", "sera")]), "tempi": timing(b)}.items():
        t.to_csv(OUT / f"{n}.csv", index=False)
        print(f"\n== {n}\n{t.to_string(index=False)}")
