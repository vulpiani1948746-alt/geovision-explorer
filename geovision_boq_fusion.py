"""GeoVision Explorer - fusione adattiva con BoQ al posto di CLIP (prova di sviluppo, dopo il test finale).

Stesso protocollo del metodo congelato (geovision_experiments.build_and_save), cambia solo il ramo visivo:
  CLIP + DINOv2   rifatto da zero con questo codice: deve ridare i numeri salvati (controllo)
  BoQ + DINOv2    BoQ DINOv2 ufficiale nel posto di CLIP
  solo BoQ        BoQ anche nel posto di DINOv2 (candidati e riferimenti per RANSAC scelti da BoQ)
Fusione: addestrata sui fotogrammi di giorno contro le sole foto (scelta della variante con leave-one-video-out).
Open-set: calibrato sul giorno (noti con il video escluso, pseudo-sconosciuti con il locale tolto), soglia di Youden.
Nessun dato di sera e nessun dato di Piazza Bologna per addestrare o scegliere. I modelli congelati non si toccano.

Valutazione (zona 1): sera fotogramma per fotogramma (noti + sconosciuti) e annunci per video (regola congelata e
"subito", con controllo GPS), giorno/sera/locale tolto + zona 2 di sera.

  python geovision_boq_fusion.py      -> results/textinplace/fusione_boq.csv, fusione_boq_annunci.csv
"""
from __future__ import annotations

import copy
import json
import time
import warnings

import numpy as np
import pandas as pd

import geovision_engine as ge
import geovision_experiments as ex
import geovision_fast as gf
import geovision_hybrid as hy
import geovision_openworld as ow
import geovision_textinplace as gt
import geovision_vpr as gv

OUT = ge.ROOT / "results/textinplace"
VARIANTS = {"CLIP + DINOv2": ("clip", "dino"), "BoQ + DINOv2": ("boq", "dino"), "solo BoQ": ("boq", "boq")}


class Store:
    def __init__(self, data):
        self.data = data

    def get(self, keys):
        import torch
        return torch.stack([self.data[k] for k in keys])


class Setup:
    """Database con il ramo visivo scelto, OCR del progetto, inlier calcolati in memoria."""

    def __init__(self, eng, slots, boq):
        self.eng, self.cfg = eng, eng.cfg
        stores = {"clip": eng.clip_store, "dino": eng.dino_store, "boq": Store(boq)}
        self.sc, self.sd = stores[slots[0]], stores[slots[1]]
        self.db = copy.copy(eng.db)
        self.db.C, self.db.D = self.sc.get(eng.db.keys), self.sd.get(eng.db.keys)
        self.ocr = gt.load_ocr()
        self.inl = ge.InlierStore(self.cfg, eng.verifier, persist=False)
        saved = json.loads((ge.CACHE_DIR / "inliers_pairs.json").read_text())
        if saved.get("sig") == self.inl.sig:
            self.inl.pairs = dict(saved["pairs"])

    def score(self, keys, view, ocr=None):
        ocr = ocr or [self.ocr(k) for k in keys]
        S = ge.score_images(keys, view, self.sc, self.sd, ocr, self.inl, use_legacy=False)
        for k in keys:
            self.eng.verifier._feat.pop(k, None)
        return S

    def grouped(self, keys, group, view_of):
        out, groups = [None] * len(keys), {}
        for i, k in enumerate(keys):
            groups.setdefault(group(k, i), []).append(i)
        for g, idx in groups.items():
            for i, s in zip(idx, self.score([keys[i] for i in idx], view_of(g))):
                out[i] = s
        return out


def train(st: Setup):
    """Fusione + open-set con il protocollo di build_and_save (giorno soltanto)."""
    db = st.db
    keys, y = ex.day_set(db)
    S = st.score(keys, db.view(photos_only=True))
    y_idx = np.array([db.pois.index(v) for v in y])
    videos = np.array([ge.video_of(k) for k in keys])
    use = ("clip", "dino") if st.sc is not st.sd else ("clip",)
    lovo = ex.lovo_accuracy(S, y_idx, videos, use)
    X, q, c, t = ex.stack_rows(S, use, y_idx)
    fusion = ge.FusionModel(ge.new_classifier().fit(X, t), use, db.pois)
    by_video = {v: ge.new_classifier().fit(X[videos[q] != v], t[videos[q] != v]) for v in np.unique(videos)}
    by_poi = {p: ge.new_classifier().fit(X[y[q] != p], t[y[q] != p]) for p in np.unique(y)}
    n = len(db.pois)
    S_k = st.grouped(keys, lambda k, i: ge.video_of(k), lambda v: db.view(exclude_video=v))
    known = ex.temporal_table(db, keys, S_k, [ex.prob_vector(by_video[ge.video_of(k)], s, use, n)
                                             for k, s in zip(keys, S_k)], st.cfg.n_temporal, y).assign(noto=1)
    S_u = st.grouped(keys, lambda k, i: y[i], lambda p: db.view(exclude_poi=p))
    unk = ex.temporal_table(db, keys, S_u, [ex.prob_vector(by_poi[y[i]], s, use, n) for i, s in enumerate(S_u)],
                            st.cfg.n_temporal, y).assign(noto=0)
    cal = pd.concat([known, unk], ignore_index=True).assign(gruppo=lambda d: d["vero"])
    openset, info, _ = ex.build_openset(cal)
    return fusion, openset, {"lovo_top1": round(lovo, 3), "soglia": round(info["soglia"], 4),
                             "auroc_oof": round(info["auroc_oof"], 3)}


def night(st: Setup, fusion, openset, links):
    """Sera, fotogramma per fotogramma: fusione da sola e sistema (media su 5 + open-set)."""
    db, res = st.db, {}
    same = lambda a, b: a == b or hy.entity_of_poi(a, links) == hy.entity_of_poi(b, links)
    for name, folder in (("noti", ex.NIGHT_TEST), ("sconosciuti", ex.NIGHT_UNKNOWN)):
        keys, y = ex.list_set(folder)
        S = st.grouped(keys, lambda k, i: ge.video_of(k) or "", lambda v: db.view(exclude_video=v or None))
        tab = ex.temporal_table(db, keys, S, [fusion.prob_vector(s) for s in S], st.cfg.n_temporal, y)
        acc = openset.p_known(tab[ge.OPENSET_FEATURES].values) >= openset.threshold
        ok = np.array([same(a, b) for a, b in zip(tab.pred_temporale, tab.vero)])
        res[name] = {"fusione R@1": np.mean([same(a, b) for a, b in zip(tab.pred_fusione, tab.vero)]),
                     "nome giusto": np.mean(acc & ok), "nome sbagliato": np.mean(acc & ~ok), "silenzio": np.mean(~acc)}
    return res


def video_tables(st: Setup, fusion, openset):
    """Uscite del ramo database per i video interi (come le cache closed_*.pkl del notebook 08)."""
    db, ocr, out = st.db, ow.OCRCache(), {}
    jobs = []
    for g in ow.ground_truth_videos(overrides=hy.OVR).itertuples():
        fr, P, day = ow.extract_frames(hy.RAW[g.sessione] / f"{g.video}.MOV"), g.poi.split("+"), g.sessione == "day1"
        jobs.append(("giorno" if day else "notte", g.video, fr,
                     db.view(photos_only=day, exclude_video=g.video if day else None)))
        if len(P) == 1 and P[0] in db.pois:
            jobs.append(("tolto", g.video, fr, db.view(photos_only=day, exclude_video=g.video, exclude_poi=P[0])))
    for v, d in (("IMG_6879", ow.OUT_DIR / "frames/IMG_6879"), ("IMG_6881", ge.OUT_DIR / "frames/IMG_6881")):
        jobs.append(("zona2", v, sorted(d.glob("*.jpg"), key=ow.time_of), db.view()))
    for tag, v, fr, view in jobs:
        keys = [ge.key_of(p) for p in fr]
        S = st.score(keys, view, [[(t, c) for t, c, *_ in it] for it in ocr.read(fr)])
        state, rows = ge.TemporalState(st.cfg.n_temporal), []
        for p, s in zip(fr, S):
            Pn, Pr, c = state.push(fusion.prob_vector(s))
            pk = float(openset.p_known(ge.openset_vector(s, Pn, Pr, c, state.choices))[0])
            rows.append({"frame": p.name, "t": ow.time_of(p), "poi_scelto": db.pois[c], "p_known": pk,
                         "accettato": pk >= openset.threshold})
        out[(tag, v)] = pd.DataFrame(rows)
    return out


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); pd.set_option("display.width", 220, "display.max_columns", 20)
    assert not hy.verify_frozen()
    eng = ge.GeoVisionEngine(verbose=False)
    for s in (eng.clip_store, eng.dino_store):
        s.save = lambda: None
    links = hy.poi_links()
    cases = gf.load()
    frames = [ge.key_of(p) for p in (ow.OUT_DIR / "frames").glob("*/*.jpg")] + \
             [ge.key_of(p) for p in (ge.OUT_DIR / "frames/IMG_6881").glob("*.jpg")]
    sets = [k for f in (ex.NIGHT_TEST, ex.NIGHT_UNKNOWN) for k in ex.list_set(f)[0]]
    import torch
    boq = {k: torch.from_numpy(v) for k, v in gv.descriptors("boq_dino", eng.db.keys + sets + frames).items()}
    summary, ann = [], []
    tag = lambda scen, light: {"noto": "giorno" if light == "giorno" else "notte"}.get(scen, scen)
    for name, slots in VARIANTS.items():
        t0 = time.time()
        st = Setup(eng, slots, boq)
        fusion, openset, info = train(st)
        n = night(st, fusion, openset, links)
        C = video_tables(st, fusion, openset)
        R = gf.compare([(s, v, l, p, C[(tag(s, l), v)], M, pos) for s, v, l, p, _, M, pos in cases])
        R = R[R.regola != "somma"]
        S = gf.summary(R).assign(variante=name)
        ann.append(S)
        summary.append({"variante": name, **info,
                        "sera: fusione R@1": round(100 * n["noti"]["fusione R@1"], 1),
                        "sera: nome giusto": round(100 * n["noti"]["nome giusto"], 1),
                        "sera: nome sbagliato": round(100 * n["noti"]["nome sbagliato"], 1),
                        "sconosciuti: nome detto": round(100 * (1 - n["sconosciuti"]["silenzio"]), 1)})
        print(name, summary[-1], f"({time.time() - t0:.0f} s)", flush=True)
        print(S.to_string(index=False), flush=True)
    pd.DataFrame(summary).to_csv(OUT / "fusione_boq.csv", index=False)
    pd.concat(ann).to_csv(OUT / "fusione_boq_annunci.csv", index=False)
    print("\n", pd.DataFrame(summary).to_string(index=False))
    print("\nAnnunci per video (con controllo GPS)\n", pd.concat(ann).to_string(index=False))
