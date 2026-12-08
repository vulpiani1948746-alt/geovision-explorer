"""GeoVision Explorer - addestramento, calibrazione e valutazione (notebook 03).

Regole anti-leakage rispettate da tutte le funzioni:
  * la fusione adattiva si addestra SOLO sui frame dei video di GIORNO (database = sole foto),
    esattamente come nel notebook 02 (sezione 14); la variante si sceglie con leave-one-video-out;
  * la soglia open-set si calibra SOLO sul giorno: noti = frame di giorno con il loro video escluso dal
    database; pseudo-sconosciuti = frame di giorno con il loro locale tolto dal database e dal
    vocabolario OCR (leave-one-POI-out). I locali sconosciuti veri di sera non sono mai visti;
  * la sera (rome_night_test, rome_night_unknown) si usa solo per la valutazione finale.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from geovision_engine import (LEGACY_INL_DAY, LEGACY_INL_NIGHT, OPENSET_FEATURES, OUT_DIR, UNKNOWN, VARIANTS,
                              FusionModel, GeoVisionEngine, InlierStore, OpenSetModel, TemporalState, abs_of,
                              fusion_rows, key_of, new_classifier, openset_vector, save_models, score_images,
                              time_of, video_of)

EVAL_DIR = OUT_DIR / "eval"
NIGHT_TEST = "data/rome_night_test"
NIGHT_UNKNOWN = "data/rome_night_unknown"


# --------------------------------------------------------------------------------------------
# Insiemi di query
# --------------------------------------------------------------------------------------------
def list_set(folder):
    from baseline_visual import list_images
    p = abs_of(folder)
    if not p.exists():
        raise FileNotFoundError(f"Cartella mancante: {p}")
    items = [(key_of(x), l) for x, l in list_images(p)]
    return [k for k, _ in items], np.array([l for _, l in items])


def day_set(db):
    keys = [k for k, ph in zip(db.keys, db.is_photo) if not ph]
    return keys, db.y[~db.is_photo]


def score_grouped(engine, keys, group_of, make_view, inl_store, use_legacy=True):
    """Scoring di molte immagini, raggruppate per vista del database (es. un gruppo per video)."""
    groups = defaultdict(list)
    for i, k in enumerate(keys):
        groups[group_of(k, i)].append(i)
    ocr = engine.ocr_store.get(keys)
    out = [None] * len(keys)
    for g, idx in groups.items():
        view = make_view(g)
        S = score_images([keys[i] for i in idx], view, engine.clip_store, engine.dino_store,
                         [ocr[i] for i in idx], inl_store, use_legacy)
        for i, s in zip(idx, S):
            out[i] = s
    inl_store.save()
    return out


# --------------------------------------------------------------------------------------------
# Fusione adattiva (notebook 02, sezione 14)
# --------------------------------------------------------------------------------------------
def stack_rows(S, use, y_idx=None):
    X, q, c = [], [], []
    for i, s in enumerate(S):
        if s.cands:
            X.append(fusion_rows(s, use)); q += [i] * len(s.cands); c += s.cands
    X, q, c = np.vstack(X), np.array(q), np.array(c)
    return (X, q, c) if y_idx is None else (X, q, c, (c == y_idx[q]).astype(int))


def decide(prob, q, c, nq):
    best, p_best = np.full(nq, -1), np.zeros(nq)
    for p, i, k in zip(prob, q, c):
        if p > p_best[i]:
            p_best[i], best[i] = p, k
    return best, p_best


def day_scores(engine):
    """Query = frame di giorno, database = sole foto (protocollo di addestramento del notebook 02)."""
    db = engine.db
    keys, y = day_set(db)
    inl = InlierStore(engine.cfg, engine.verifier, legacy_files=[LEGACY_INL_DAY])
    view = db.view(photos_only=True)
    S = score_grouped(engine, keys, lambda k, i: "all", lambda g: view, inl)
    return keys, y, S


def lovo_accuracy(S, y_idx, videos, use):
    X, q, c, t = stack_rows(S, use, y_idx)
    pred = np.full(len(S), -1)
    for v in np.unique(videos):
        out = videos[q] == v
        m = new_classifier().fit(X[~out], t[~out])
        b, _ = decide(m.predict_proba(X[out])[:, 1], q[out], c[out], len(S))
        pred[videos == v] = b[videos == v]
    return float(np.mean(pred == y_idx))


def build_fusion(engine, S=None, keys=None, y=None):
    db = engine.db
    if S is None:
        keys, y, S = day_scores(engine)
    y_idx = np.array([db.pois.index(v) for v in y])
    videos = np.array([video_of(k) for k in keys])
    lovo = {name: lovo_accuracy(S, y_idx, videos, use) for name, use in VARIANTS.items()}
    chosen = max(lovo, key=lovo.get)
    use = VARIANTS[chosen]
    X, q, c, t = stack_rows(S, use, y_idx)
    fusion = FusionModel(new_classifier().fit(X, t), use, db.pois)
    info = {"protocol": "query = frame di giorno, database = sole foto (notebook 02, sez. 14)",
            "n_query": len(S), "n_coppie": int(len(X)), "lovo_top1": {k: round(v, 3) for k, v in lovo.items()},
            "variante_scelta": chosen}
    return fusion, info


def fusion_models_for_calibration(engine, S, keys, y, use):
    """Modelli 'fuori campione' per la calibrazione: uno per video escluso, uno per locale escluso."""
    db = engine.db
    y_idx = np.array([db.pois.index(v) for v in y])
    videos = np.array([video_of(k) for k in keys])
    X, q, c, t = stack_rows(S, use, y_idx)
    by_video = {v: new_classifier().fit(X[videos[q] != v], t[videos[q] != v]) for v in np.unique(videos)}
    by_poi = {p: new_classifier().fit(X[y[q] != p], t[y[q] != p]) for p in np.unique(y)}
    return by_video, by_poi


def prob_vector(pipe, s, use, n):
    p = np.zeros(n)
    if s.cands:
        p[s.cands] = pipe.predict_proba(fusion_rows(s, use))[:, 1]
    return p


# --------------------------------------------------------------------------------------------
# Aggregazione temporale + feature open-set, per sequenze (un video = una sequenza)
# --------------------------------------------------------------------------------------------
def sequences(keys):
    seq = defaultdict(list)
    for i, k in enumerate(keys):
        v = video_of(k)
        seq[v if v else f"foto:{k}"].append(i)
    return {v: sorted(ix, key=lambda i: time_of(keys[i])) for v, ix in seq.items()}


def temporal_table(db, keys, S, P, n, y=None):
    pois = db.pois
    rows = []
    for vid, idx in sequences(keys).items():
        st = TemporalState(n)
        for i in idx:
            Pn_s, Pr_s, ch = st.push(P[i])
            s = S[i]
            xo = openset_vector(s, Pn_s, Pr_s, ch, st.choices)
            r = {"idx": i, "key": keys[i], "video": vid, "t": time_of(keys[i]),
                 "is_frame": not vid.startswith("foto:"),
                 "pred_clip": pois[int(s.sc.argmax())], "pred_dino": pois[int(s.sd.argmax())],
                 "pred_ocr": pois[int(s.t.argmax())] if s.t.max() > 0 else "nessuna",
                 "pred_fusione": pois[int(P[i].argmax())] if P[i].sum() > 0 else pois[int(s.sc.argmax())],
                 "p_fusione": float(P[i].max()),
                 "pred_temporale": pois[ch], "conf_temporale": float(Pn_s[ch])}
            r.update(dict(zip(OPENSET_FEATURES, xo)))
            if y is not None:
                r["vero"] = y[i]
            rows.append(r)
    return pd.DataFrame(rows).sort_values("idx").reset_index(drop=True)


# --------------------------------------------------------------------------------------------
# Calibrazione open-set (solo giorno)
# --------------------------------------------------------------------------------------------
def calibration_table(engine, fusion_use, S_day=None, keys=None, y=None):
    db, cfg = engine.db, engine.cfg
    if S_day is None:
        keys, y, S_day = day_scores(engine)
    by_video, by_poi = fusion_models_for_calibration(engine, S_day, keys, y, fusion_use)
    inl = InlierStore(cfg, engine.verifier)          # nessuna cache legacy: viste del database nuove
    n = len(db.pois)

    # noti: il video della query non è nel database (come per un video nuovo)
    t0 = time.time()
    S_k = score_grouped(engine, keys, lambda k, i: video_of(k), lambda v: db.view(exclude_video=v), inl, False)
    P_k = [prob_vector(by_video[video_of(k)], s, fusion_use, n) for k, s in zip(keys, S_k)]
    known = temporal_table(db, keys, S_k, P_k, cfg.n_temporal, y)
    known["noto"] = 1
    # pseudo-sconosciuti: il locale della query è tolto da database e vocabolario OCR
    S_u = score_grouped(engine, keys, lambda k, i: y[i], lambda p: db.view(exclude_poi=p), inl, False)
    P_u = [prob_vector(by_poi[y[i]], s, fusion_use, n) for i, s in enumerate(S_u)]
    unk = temporal_table(db, keys, S_u, P_u, cfg.n_temporal, y)
    unk["noto"] = 0
    cal = pd.concat([known, unk], ignore_index=True)
    cal["gruppo"] = cal["vero"]                         # CV per locale: noto e pseudo-ignoto insieme
    print(f"calibrazione: {len(known)} noti + {len(unk)} pseudo-sconosciuti ({time.time() - t0:.0f} s)")
    return cal


def youden_threshold(y, score):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, score)
    j = np.argmax(tpr - fpr)
    return float(thr[j]), float(tpr[j]), float(fpr[j])


def build_openset(cal: pd.DataFrame):
    from sklearn.metrics import roc_auc_score
    X, y, g = cal[OPENSET_FEATURES].values, cal["noto"].values, cal["gruppo"].values
    oof = np.zeros(len(cal))
    for p in np.unique(g):                              # leave-one-POI-out
        m = new_classifier(balanced=True).fit(X[g != p], y[g != p])
        oof[g == p] = m.predict_proba(X[g == p])[:, 1]
    thr, tpr, fpr = youden_threshold(y, oof)
    model = OpenSetModel(new_classifier(balanced=True).fit(X, y), thr)
    # regola semplice di confronto: soglia sulla sola probabilità del fusore (sempre scelta sul giorno)
    thr_p, tpr_p, fpr_p = youden_threshold(y, cal["p_top"].values)
    info = {"protocol": "noti = frame di giorno (video escluso dal DB); pseudo-sconosciuti = frame di giorno "
                        "con il loro locale tolto da DB e vocabolario OCR; CV leave-one-POI-out",
            "n_noti": int(y.sum()), "n_pseudo_sconosciuti": int((1 - y).sum()),
            "criterio_soglia": "massimo dell'indice di Youden J = TPR - FPR sulle probabilità fuori campione",
            "soglia": thr, "auroc_oof": float(roc_auc_score(y, oof)), "tpr_oof": tpr, "fpr_oof": fpr,
            "baseline_p_top": {"soglia": thr_p, "auroc": float(roc_auc_score(y, cal["p_top"])),
                               "tpr": tpr_p, "fpr": fpr_p}}
    cal = cal.assign(p_known_oof=oof)
    return model, info, cal


def build_and_save(engine):
    """Ricostruisce fusione + open-set dalla logica del notebook 02 e li salva con il manifest."""
    t0 = time.time()
    keys, y, S = day_scores(engine)
    fusion, f_info = build_fusion(engine, S, keys, y)
    print(f"fusione: LOVO giorno {f_info['lovo_top1']} -> {f_info['variante_scelta']}")
    cal = calibration_table(engine, fusion.use, S, keys, y)
    openset, o_info, cal = build_openset(cal)
    print(f"open-set: AUROC fuori campione (giorno) {o_info['auroc_oof']:.3f}, soglia {o_info['soglia']:.3f}")
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    cal.to_csv(EVAL_DIR / "openset_calibrazione_giorno.csv", index=False)
    info = {"fusione": f_info, "open_set": o_info, "n_temporale": engine.cfg.n_temporal,
            "durata_s": round(time.time() - t0, 1),
            "nota": "nessun dato di sera usato per addestrare o calibrare"}
    return save_models(fusion, openset, engine.db, engine.cfg, info)


# --------------------------------------------------------------------------------------------
# Valutazione sulla sera
# --------------------------------------------------------------------------------------------
def night_scores(engine):
    """Punteggi della sera (database = foto + frame di giorno). Nessun addestramento: solo inferenza."""
    db, cfg = engine.db, engine.cfg
    inl = InlierStore(cfg, engine.verifier, legacy_files=[LEGACY_INL_NIGHT])
    out = {}
    for name, folder in [("noti", NIGHT_TEST), ("sconosciuti", NIGHT_UNKNOWN)]:
        keys, y = list_set(folder)
        S = score_grouped(engine, keys, lambda k, i: video_of(k) or "", lambda v: db.view(exclude_video=v or None),
                          inl)
        P = [engine.fusion.prob_vector(s) for s in S]
        out[name] = (keys, y, S, P)
    return out


def night_tables(engine, scores=None, n=None):
    """Tabelle per immagine della sera, con aggregazione temporale e decisione open-set."""
    scores = scores or night_scores(engine)
    out = {}
    for name, (keys, y, S, P) in scores.items():
        tab = temporal_table(engine.db, keys, S, P, n or engine.cfg.n_temporal, y)
        tab["p_known"] = engine.openset.p_known(tab[OPENSET_FEATURES].values)
        tab["accettato"] = tab["p_known"] >= engine.openset.threshold
        tab["pred_openset"] = np.where(tab["accettato"], tab["pred_temporale"], UNKNOWN)
        tab["noto"] = int(name == "noti")
        out[name] = tab
    return out


def night_recalibration_lovo(known, unknown, col="p_known"):
    """Analisi di sensibilità (NON il protocollo principale): soglia scelta di sera con leave-one-video-out.
    Per ogni video la soglia viene scelta (Youden) sugli ALTRI video di sera, noti e sconosciuti."""
    d = pd.concat([known[known["is_frame"]], unknown[unknown["is_frame"]]], ignore_index=True)
    pred_unk = np.zeros(len(d), int)
    thr_v = {}
    for v in d["video"].unique():
        rest = d[d["video"] != v]
        thr, _, _ = youden_threshold(rest["noto"].values, rest[col].values)
        thr_v[v] = thr
        pred_unk[(d["video"] == v).values] = (d.loc[d["video"] == v, col] < thr).astype(int).values
    return d.assign(pred_unk=pred_unk), thr_v


def ablation(known: pd.DataFrame, unknown: pd.DataFrame) -> pd.DataFrame:
    fr = known["is_frame"]
    acc = lambda col, m=slice(None): float(np.mean(known.loc[m, col] == known.loc[m, "vero"]))
    rows = [("A", "solo CLIP (centered, DB foto + frame)", "pred_clip"),
            ("B", "solo DINOv2 (centered, DB foto + frame)", "pred_dino"),
            ("C", "solo OCR (astensione = errore)", "pred_ocr"),
            ("D", "fusione adattiva CLIP + DINOv2 + OCR + RANSAC", "pred_fusione"),
            ("E", "D + aggregazione temporale (N = 5)", "pred_temporale")]
    tab = [{"metodo": m, "descrizione": d, "top-1 sera (tutte, n=%d)" % len(known): acc(c),
            "top-1 sera (solo fotogrammi, n=%d)" % fr.sum(): acc(c, fr)} for m, d, c in rows]
    kf, uf = known[fr], unknown[unknown["is_frame"]]
    ok_known = (kf["pred_openset"] == kf["vero"]).mean()
    rej_unk = (uf["pred_openset"] == UNKNOWN).mean()
    both = np.concatenate([(kf["pred_openset"] == kf["vero"]).values, (uf["pred_openset"] == UNKNOWN).values])
    tab.append({"metodo": "F", "descrizione": "E + rifiuto open-set (noti + sconosciuti)",
                "top-1 sera (tutte, n=%d)" % len(known): float((known["pred_openset"] == known["vero"]).mean()),
                "top-1 sera (solo fotogrammi, n=%d)" % fr.sum(): float(ok_known),
                "sconosciuti rifiutati": float(rej_unk), "accuratezza open-set (noti + ignoti)": float(both.mean())})
    return pd.DataFrame(tab)


def openset_metrics(known, unknown, score_col="p_known", thr=None):
    """Metriche con 'sconosciuto' come classe positiva, solo sui fotogrammi dei video."""
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_auc_score
    kf, uf = known[known["is_frame"]], unknown[unknown["is_frame"]]
    y_unk = np.r_[np.zeros(len(kf)), np.ones(len(uf))]
    s_unk = -np.r_[kf[score_col].values, uf[score_col].values]          # più alto = più "sconosciuto"
    pred_unk = (-s_unk < thr).astype(int)
    p, r, f, _ = precision_recall_fscore_support(y_unk, pred_unk, average="binary", zero_division=0)
    cm = confusion_matrix(y_unk, pred_unk, labels=[0, 1])
    return {"precision": p, "recall": r, "f1": f, "auroc": roc_auc_score(y_unk, s_unk),
            "cm": pd.DataFrame(cm, index=["vero: noto", "vero: sconosciuto"],
                               columns=["predetto: noto", "predetto: sconosciuto"])}


def video_level(tab: pd.DataFrame, col: str) -> pd.DataFrame:
    """Decisione per video = voto di maggioranza dei fotogrammi (per 'pred_openset' il video è
    'sconosciuto' se meno della metà dei fotogrammi è accettata, come in GeoVisionEngine.summarize)."""
    rows = []
    for v, g in tab[tab["is_frame"]].groupby("video"):
        if col == "pred_openset":
            acc = g[g[col] != UNKNOWN]
            pred = UNKNOWN if len(acc) < 0.5 * len(g) else acc[col].value_counts().idxmax()
        else:
            pred = g[col].value_counts().idxmax()
        rows.append({"video": v, "vero": g["vero"].iloc[0], "pred": pred, "fotogrammi": len(g),
                     "quota_maggioranza": round(g[col].value_counts().iloc[0] / len(g), 2)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    eng = GeoVisionEngine()
    eng.load_or_build(rebuild=True)
    t = night_tables(eng)
    print(ablation(t["noti"], t["sconosciuti"]).round(3).to_string())
