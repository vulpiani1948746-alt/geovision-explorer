"""GeoVision Explorer - fase 3: sistema IBRIDO (notebook 08).

Due rami sugli stessi fotogrammi (1 ogni 0,5 s, 1280 px), entrambi causali (solo passato e presente):

  ramo "database" (chiuso, notebook 02/03): CLIP + DINOv2 + OCR + SIFT/RANSAC -> fusione adattiva ->
      aggregazione temporale -> rifiuto open-set. Riconosce solo i locali che ha nel database di foto,
      ma non ha bisogno di leggere l'insegna.
  ramo "mappa" (aperto, notebook 04/06/07): EasyOCR (+ CLAHE) -> filtro "è un negozio?" -> nomi
      OpenStreetMap vicini al GPS. Riconosce anche locali mai visti, ma solo se legge il nome.

Regola ibrida (fissata PRIMA di vedere i risultati): per ogni fotogramma
  1. se il ramo database ACCETTA un locale (open-set), vale quello;
  2. altrimenti, se il ramo mappa ha un nome, vale quello;
  3. altrimenti niente nome.
Poi la stessa regola di annuncio del notebook 04 (stessa entità in >= 2 degli ultimi 4 fotogrammi,
non ripetuta entro 15 s). Un locale del database collegato a OpenStreetMap (annotations/osm_matches.csv)
è la STESSA entità del suo nome OSM: le due fonti si sommano invece di contraddirsi.

Nessun modello viene riaddestrato: fusione e open-set sono quelli salvati (addestrati solo sul giorno).
"""
from __future__ import annotations

import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

import geovision_openworld as ow

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "hybrid"
CACHE = OUT / "cache"
OVR = {"P04": "Pezzotti", "P22": "On The Road"}       # correzioni a osm_matches.csv (notebook 04)


# --------------------------------------------------------------------------------------------
# Collegamento database <-> mappa
# --------------------------------------------------------------------------------------------
def poi_links(overrides=OVR) -> pd.DataFrame:
    m = pd.read_csv(ROOT / "annotations/osm_matches.csv")
    m["osm"] = [overrides.get(p, n if on == "yes" else None) for p, on, n in zip(m.poi_id, m.on_osm, m.osm_name)]
    return m.set_index("poi_id")


def entity_of_poi(poi, links) -> str:
    """Identità comune: il nome OSM normalizzato se il locale è in mappa, altrimenti 'db:Pxx'."""
    if poi in links.index and isinstance(links.loc[poi, "osm"], str):
        return "osm:" + ow.normalize(links.loc[poi, "osm"])
    return f"db:{poi}"


def entity_of_osm(name) -> str:
    return "osm:" + ow.normalize(name)


# --------------------------------------------------------------------------------------------
# Ramo database su fotogrammi già estratti (stessa logica di LiveSession.process, OCR dalla cache)
# --------------------------------------------------------------------------------------------
def closed_branch(eng, name: str, frames: list[Path], ocr_items: list[list], view, tag: str) -> pd.DataFrame:
    """Per ogni fotogramma: locale scelto, accettato o no dall'open-set, p_known. Con cache su disco."""
    from geovision_engine import InlierStore, TemporalState, openset_vector, key_of, TIMER_KEYS
    f = CACHE / f"closed_{tag}_{name}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    eng.inl_live = InlierStore(eng.cfg, eng.verifier, persist=False)
    state = TemporalState(eng.cfg.n_temporal)
    timer = {k: 0.0 for k in TIMER_KEYS}
    rows = []
    for p, items in zip(frames, ocr_items):
        key = key_of(p)
        ocr = [(t, c) for t, c, _ in items]
        sco = eng.score_frame(key, view, ocr, timer)
        P_raw = eng.fusion.prob_vector(sco)
        Pn_s, Pr_s, choice = state.push(P_raw)
        xo = openset_vector(sco, Pn_s, Pr_s, choice, state.choices)
        pk = float(eng.openset.p_known(xo)[0])
        poi = eng.db.pois[choice]
        rows.append({"frame": p.name, "t": ow.time_of(p), "poi_scelto": poi, "p_known": pk,
                     "accettato": pk >= eng.openset.threshold, "conf": float(Pn_s[choice]),
                     "clip_top": eng.db.pois[int(sco.sc.argmax())], "inlier": int(sco.inl.get(choice, 0))})
    df = pd.DataFrame(rows)
    CACHE.mkdir(parents=True, exist_ok=True)
    f.write_bytes(pickle.dumps(df))
    return df


# --------------------------------------------------------------------------------------------
# Unione e annunci
# --------------------------------------------------------------------------------------------
def frame_labels(closed: pd.DataFrame | None, open_df: pd.DataFrame | None, links, rule: str, db_names: dict):
    """Etichetta per fotogramma secondo la regola: 'database', 'mappa', 'ibrido' (database prima),
    'ibrido_mappa_prima' (analisi). Restituisce liste (entità, nome da dire, fonte)."""
    n = len(closed) if closed is not None else len(open_df)
    out = []
    for i in range(n):
        db = None
        if closed is not None and closed.accettato.iloc[i]:
            poi = closed.poi_scelto.iloc[i]
            db = (entity_of_poi(poi, links), db_names.get(poi, poi), "database")
        mp = None
        if open_df is not None and isinstance(open_df.pred.iloc[i], str):
            mp = (entity_of_osm(open_df.pred.iloc[i]), open_df.pred.iloc[i], "mappa")
        if rule == "database":
            out.append(db)
        elif rule == "mappa":
            out.append(mp)
        elif rule == "ibrido":
            out.append(db or mp)
        elif rule == "ibrido_mappa_prima":
            out.append(mp or db)
        else:
            raise ValueError(rule)
    return out


def announce(times, labels, window=4, min_votes=2, cooldown=15.0) -> pd.DataFrame:
    """Stessa regola del notebook 04: stessa entità in >= min_votes degli ultimi `window` fotogrammi."""
    recent, last, ann = [], {}, []
    for t, lab in zip(times, labels):
        recent = (recent + [lab[0] if lab else None])[-window:]
        if lab and sum(r == lab[0] for r in recent) >= min_votes and t - last.get(lab[0], -1e9) >= cooldown:
            last[lab[0]] = t
            ann.append({"t": t, "entita": lab[0], "nome": lab[1], "fonte": lab[2]})
    return pd.DataFrame(ann, columns=["t", "entita", "nome", "fonte"])


def expected_entities(pois: list[str], links) -> set:
    return {entity_of_poi(p, links) for p in pois}


def evaluate(ann: pd.DataFrame, pois: list[str], links, allowed_other=()) -> dict:
    exp = expected_entities(pois, links)
    got = set(ann.entita) if len(ann) else set()
    allowed = {entity_of_osm(a) for a in allowed_other}
    return {"attesi": len(exp), "giusti": len(got & exp), "sbagliati": len(got - exp - allowed),
            "nomi_sbagliati": sorted(got - exp - allowed), "fonti": ",".join(sorted(set(ann.fonte))) if len(ann) else ""}


def poi_kind(poi, links, in_db: set) -> str:
    on_map = poi in links.index and isinstance(links.loc[poi, "osm"], str)
    return {(True, True): "database e mappa", (True, False): "solo database",
            (False, True): "solo mappa", (False, False): "né database né mappa"}[(poi in in_db, on_map)]


# --------------------------------------------------------------------------------------------
# Analisi (idea nata guardando gli errori: da confermare sul test sigillato)
# --------------------------------------------------------------------------------------------
GEO_MAX_M = 60.0          # oltre questa distanza dal GPS attuale il locale del database non è plausibile


def db_locations(sessions=("day1",)) -> dict:
    """Posizione nota di ogni locale del database = media del GPS dei suoi video di GIORNO
    (lo stesso materiale con cui è costruito il database), come un indirizzo salvato."""
    RAW = {"day1": ROOT / "data/rome/day1_2026-12-02_raw", "night1": ROOT / "data/rome/night1_2026-12-04_raw"}
    gt = ow.ground_truth_videos(overrides=OVR)
    pos = {}
    for g in gt.itertuples():
        if g.sessione not in sessions:
            continue
        p = ow.read_video_gps(RAW[g.sessione] / f"{g.video}.MOV")
        for poi in g.poi.split("+"):
            pos.setdefault(poi, []).append((p["lat"], p["lon"]))
    return {k: tuple(np.mean(v, 0)) for k, v in pos.items()}


def geo_check(closed: pd.DataFrame, here, locations: dict, max_m=GEO_MAX_M) -> pd.DataFrame:
    """Il ramo database vale solo se il locale scelto è vicino alla posizione attuale (se nota)."""
    c = closed.copy()
    if here is None:
        return c
    far = [p in locations and ow.distance_m(here[0], here[1], *locations[p]) > max_m for p in c.poi_scelto]
    c["accettato"] = c.accettato & ~np.array(far)
    return c


# --------------------------------------------------------------------------------------------
# Calcolo del ramo database per tutti gli scenari (il motore si carica solo se manca qualcosa)
# --------------------------------------------------------------------------------------------
RAW = {"day1": ROOT / "data/rome/day1_2026-12-02_raw", "night1": ROOT / "data/rome/night1_2026-12-04_raw"}
Z2_MOV = Path.home() / "Downloads/drive-download-20261207T152347Z-1-001/IMG_6879.MOV"


def scenario_jobs():
    """(scenario, video, fotogrammi, sessione, pois, come costruire la vista del database).
    normale: giorno -> database di sole foto senza il video stesso (come il notebook 02); sera -> foto + giorno.
    tolto:   come normale, ma il locale del video è TOLTO dal database e dal vocabolario OCR
             (simula un locale nuovo, mai visto); solo video con un locale che è nel database.
    zona2:   strada mai vista (nessun locale nel database)."""
    in_db = {p.name for p in (ROOT / "data/rome_reference").iterdir() if p.is_dir()}
    jobs = []
    for g in ow.ground_truth_videos(overrides=OVR).itertuples():
        fr = ow.extract_frames(RAW[g.sessione] / f"{g.video}.MOV")
        pois = g.poi.split("+")
        day = g.sessione == "day1"
        jobs.append(("giorno" if day else "notte", g.video, fr, g.sessione, pois,
                     lambda db, v=g.video, d=day: db.view(photos_only=d, exclude_video=v if d else None)))
        if len(pois) == 1 and pois[0] in in_db:
            jobs.append(("tolto", g.video, fr, g.sessione, pois,
                         lambda db, v=g.video, d=day, p=pois[0]: db.view(photos_only=d, exclude_video=v, exclude_poi=p)))
    jobs.append(("zona2", "IMG_6879", ow.extract_frames(Z2_MOV), "zona2", [], lambda db: db.view()))
    jobs.append(("zona2", "IMG_6881", sorted((ROOT / "results/advanced_demo/frames/IMG_6881").glob("*.jpg"),
                                             key=ow.time_of), "zona2", [], lambda db: db.view()))
    return jobs


def ensure_closed(jobs, progress=print) -> dict:
    """{(scenario, video): tabella del ramo database}. Calcola solo quello che non è in cache."""
    out, eng, ocr = {}, None, ow.OCRCache()
    for tag, name, fr, _, _, make_view in jobs:
        f = CACHE / f"closed_{tag}_{name}.pkl"
        if not f.exists():
            if eng is None:
                from geovision_engine import GeoVisionEngine
                eng = GeoVisionEngine(verbose=False).load_or_build()
                eng.warmup()
            t0 = time.time()
            closed_branch(eng, name, fr, ocr.read(fr), make_view(eng.db), tag)
            progress(f"{tag} {name}: {time.time() - t0:.0f} s")
        out[(tag, name)] = pd.read_pickle(f)
    return out


# --------------------------------------------------------------------------------------------
# Metodo congelato per il test sigillato (fase 4)
# --------------------------------------------------------------------------------------------
FROZEN_JSON = ROOT / "annotations" / "metodo_congelato.json"
FROZEN_FILES = ["geovision_hybrid.py", "geovision_openworld.py", "geovision_read.py", "geovision_signs.py",
                "geovision_engine.py", "geovision_experiments.py", "annotations/sign_labels.csv",
                "results/advanced_demo/models/fusion.joblib", "results/advanced_demo/models/openset.joblib"]
FROZEN = {"regola": "ibrido (prima il database, poi la mappa)",
          "ocr_mappa": "clahe",                                   # fase 2
          "filtro": {"keep": 0.95, "gruppi_addestramento": ["zona1", "esquilino_sanlorenzo", "via_ariosto", "zona2"]},
          "controllo_gps_m": GEO_MAX_M,                           # deciso il 12/12/2026, prima del test
          "annuncio": {"finestra": 4, "voti_minimi": 2, "pausa_s": 15.0},
          "raggio_candidati_osm_m": 250, "passo_fotogrammi_s": 0.5}


def _sha(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def freeze(note: str = "") -> dict:
    """Scrive parametri e impronte (sha256) dei file del metodo: prova che al test non è cambiato nulla."""
    import json
    from dataclasses import asdict
    rec = {"data": time.strftime("%Y-%m-%d %H:%M"), "note": note, "parametri": FROZEN,
           "confronto_nomi": asdict(ow.MatchConfig()), "impronte": {f: _sha(ROOT / f) for f in FROZEN_FILES}}
    FROZEN_JSON.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def verify_frozen() -> list[str]:
    """File del metodo cambiati dopo il congelamento (lista vuota = tutto come deciso)."""
    import json
    rec = json.loads(FROZEN_JSON.read_text())
    return [f for f, h in rec["impronte"].items() if not (ROOT / f).exists() or _sha(ROOT / f) != h]
