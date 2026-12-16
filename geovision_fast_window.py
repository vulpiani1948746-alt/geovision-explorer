"""GeoVision Explorer - quanto pesa la media temporale del ramo foto sul ritardo degli annunci?

Il metodo congelato fa la media degli ultimi N = 5 fotogrammi. Qui si ricalcola il ramo foto con N = 5, 4, 3, 2, 1
sui soli dati di sviluppo (zona 1 e zona 2 di sera), con i modelli congelati e senza riaddestrare niente.
La soglia open-set resta quella calibrata con N = 5. Piazza Bologna non viene usata.

  python geovision_fast_window.py     la prima volta circa 6 minuti, poi usa results/annunci_rapidi_punteggi.pkl
"""
from __future__ import annotations

import pickle
import warnings

import pandas as pd

import geovision_engine as ge
import geovision_fast as gf
import geovision_hybrid as hy
import geovision_openworld as ow

SCORES = hy.ROOT / "results/annunci_rapidi_punteggi.pkl"
OUT = hy.ROOT / "results/annunci_rapidi_media.csv"


def frame_scores() -> tuple[dict, list]:
    """Punteggi per fotogramma PRIMA della media temporale: {(scenario, video): [(t, file, punteggi, probabilità)]}."""
    if SCORES.exists():
        return pickle.loads(SCORES.read_bytes())
    from PIL import Image
    eng = ge.GeoVisionEngine(verbose=False)
    eng.fusion, eng.openset, _, problems = ge.load_models(eng.db, eng.cfg)
    assert not problems, problems
    eng.warmup(); inl = ge.InlierStore(eng.cfg, eng.verifier, persist=False); ocr, emb, db = ow.OCRCache(), {}, eng.db
    jobs = []
    for g in ow.ground_truth_videos(overrides=hy.OVR).itertuples():
        fr, pois, day = ow.extract_frames(hy.RAW[g.sessione] / f"{g.video}.MOV"), g.poi.split("+"), g.sessione == "day1"
        jobs.append(("giorno" if day else "notte", g.video, fr, db.view(photos_only=day, exclude_video=g.video if day else None)))
        if len(pois) == 1 and pois[0] in db.pois:
            jobs.append(("tolto", g.video, fr, db.view(photos_only=day, exclude_video=g.video, exclude_poi=pois[0])))
    for v, d in (("IMG_6879", ow.OUT_DIR / "frames/IMG_6879"), ("IMG_6881", ge.OUT_DIR / "frames/IMG_6881")):
        jobs.append(("zona2", v, sorted(d.glob("*.jpg"), key=ow.time_of), db.view()))
    res = {}
    for tag, v, frames, view in jobs:
        rows = []
        for p, items in zip(frames, ocr.read(frames)):
            if p not in emb:
                im = [Image.open(p).convert("RGB")]; emb[p] = eng.enc.embed_clip(im), eng.enc.embed_dino(im)
            a, b = view.sims(*emb[p]); Sc, Sd, k = view.per_poi(a)[0], view.per_poi(b)[0], ge.key_of(p)
            T = ge.ocr_vector([(t, c) for t, c, _ in items], view.kw, view.idf, db.pois, eng.cfg.ocr_min_sim)
            cands = ge.candidate_set(Sc, Sd, T, eng.cfg.top_k)
            refs = {c: view.refs_for(b[0], c, eng.cfg.m_ref) for c in cands}
            inl.prefetch([(k, r) for c in cands for r in refs[c]])
            s = ge.ImageScores(k, Sc, Sd, T, cands, {c: inl.poi(k, db.pois[c], refs[c], False) for c in cands})
            rows.append((ow.time_of(p), p.name, s, eng.fusion.prob_vector(s)))
        for p in frames:
            eng.verifier._feat.pop(ge.key_of(p), None)
        res[(tag, v)] = rows; print(tag, v, flush=True)
    SCORES.write_bytes(pickle.dumps((res, db.pois)))
    return res, db.pois


def closed(rows, n, pois, openset) -> pd.DataFrame:
    state, out = ge.TemporalState(n), []
    for t, f, s, P in rows:
        Pn, Pr, c = state.push(P)
        pk = float(openset.p_known(ge.openset_vector(s, Pn, Pr, c, state.choices))[0])
        out.append({"frame": f, "t": t, "poi_scelto": pois[c], "p_known": pk, "accettato": pk >= openset.threshold})
    return pd.DataFrame(out)


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); pd.set_option("display.width", 200, "display.max_columns", 20)
    import joblib
    assert not hy.verify_frozen()
    o = joblib.load(ge.MODEL_DIR / "openset.joblib"); ops = ge.OpenSetModel(o["pipe"], o["threshold"], o["features"])
    scores, pois = frame_scores(); cases = gf.load()
    tag = lambda scen, light: {"noto": "giorno" if light == "giorno" else "notte"}.get(scen, scen)
    n_acc = same = 0
    for (t, v), rows in scores.items():                         # controllo contro le uscite salvate (N = 5)
        old, new = pd.read_pickle(hy.CACHE / f"closed_{t}_{v}.pkl"), closed(rows, 5, pois, ops)
        n_acc += int(old.accettato.sum()); same += int((old.accettato.values & (old.poi_scelto.values == new.poi_scelto.values)).sum())
    print(f"fotogrammi accettati nelle uscite salvate: {n_acc}, stesso locale qui: {same}")
    out = []
    for gps in (True, False):
        base = None
        for n in (5, 4, 3, 2, 1):
            R = gf.compare([(s, v, l, p, closed(scores[(tag(s, l), v)], n, pois, ops), M, pos) for s, v, l, p, _, M, pos in cases], gps)
            R = R[R.regola != "somma"]
            if base is None:
                base = R[R.regola == "congelata"].set_index(["scenario", "video", "locale"]).t_annuncio
            S = gf.summary(R)
            for i, rule in enumerate(S.regola):                 # anticipo rispetto a N = 5 + regola congelata
                g = (base - R[R.regola == rule].set_index(["scenario", "video", "locale"]).t_annuncio).dropna()
                S.loc[i, ["anticipo medio (s)", "annunci anticipati", "ritardati"]] = [round(g.mean(), 2), f"{(g > 0).sum()}/{len(g)}", int((g < 0).sum())]
            S.insert(0, "N", n); S.insert(0, "controllo GPS", gps); out.append(S)
    T = pd.concat(out); T.to_csv(OUT, index=False); print(T.to_string(index=False))
