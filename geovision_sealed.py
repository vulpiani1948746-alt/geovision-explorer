"""GeoVision Explorer - fase 4: test sigillato su Piazza Bologna (notebook 09).

Usa il metodo congelato (annotations/metodo_congelato.json) senza cambiarlo: qui ci sono solo i dati
(database della zona nuova, percorsi), il protocollo scritto PRIMA dell'esecuzione e il conteggio.

  python geovision_sealed.py prova      prova del codice sui soli dati di sviluppo (zona 1)
  python geovision_sealed.py protocollo scrive annotations/protocollo_test.json
  python geovision_sealed.py test       esegue il test UNA volta (se l'esito esiste già si ferma)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import geovision_hybrid as hy
import geovision_openworld as ow
import prepare_piazza_bologna as pb

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results/phase4"
REF, NAMES = OUT / "reference", OUT / "poi_names.csv"
PROTOCOL, RESULT = ROOT / "annotations/protocollo_test.json", OUT / "esito.pkl"
DAY, EVENING = ["IMG_6957", "IMG_6958", "IMG_0005"], ["IMG_6961", "IMG_6962", "IMG_6963", "IMG_7003"]
MAX_REF = 50                # fotogrammi di riferimento per locale (zona 1: da 13 a 51)
WALK_MS = 1.2               # passo tipico, usato quando del percorso si conosce la strada ma non la fine
TOL_S = 3.0                 # tolleranza della misura severa sul tempo

# Percorsi: punto GPS di partenza + strade dette da chi ha filmato, con le coordinate di OpenStreetMap.
# NON usano i secondi annotati. length_m None = il percorso finisce dove finisce il video.
LEGA = [(41.90924, 12.52160), (41.90876, 12.52340), (41.90870, 12.52363)]
ROUTES = {"IMG_7003": {"pts": [(41.90910, 12.52040), (41.90926, 12.52105), (41.90928, 12.52133), *LEGA], "speed": WALK_MS},
          "IMG_6958": {"pts": [(41.90910, 12.52140), *LEGA], "speed": WALK_MS},
          "IMG_0005": {"pts": [(41.90970, 12.52100), (41.91168, 12.52086), (41.91324, 12.52072)], "speed": None}}


def annotations() -> pd.DataFrame:
    g = pd.concat([pd.read_csv(pb.GT), pd.read_csv(pb.GT2)], ignore_index=True)
    g = g[g.si_vede == "si"].copy()
    ids = {n: f"Q{i:02d}" for i, n in enumerate(sorted(g.negozio.unique(), key=str.lower), 1)}
    g["poi"] = g.negozio.map(ids)
    return g[["video", "momento", "poi", "negozio", "da_secondo", "a_secondo"]].reset_index(drop=True)


def osm_zone() -> pd.DataFrame:
    return ow.osm_pois([(p["lat"], p["lon"]) for p in (ow.read_video_gps(pb.SRC / f"{v}.MOV") for v in pb.VIDEOS)],
                       radius_m=250)


def links(gt, osm) -> pd.DataFrame:
    """Nome OSM dei locali annotati: solo nome identico (normalizzato). 'Piadineria' non è 'La Piadineria'."""
    on = {ow.normalize(n): n for n in osm.name}
    rows = {r.poi: on.get(ow.normalize(r.negozio)) for r in gt.itertuples()}
    zone1 = hy.poi_links()[["osm"]]
    return pd.concat([zone1, pd.DataFrame({"osm": pd.Series(rows, dtype=object)})])


def position_fn(video, duration):
    """Posizione al tempo t: percorso se noto, altrimenti il GPS di partenza del video."""
    if video not in ROUTES:
        p = ow.read_video_gps(pb.SRC / f"{video}.MOV")
        return lambda t: (p["lat"], p["lon"])
    pts, speed = ROUTES[video]["pts"], ROUTES[video]["speed"]
    length = sum(ow.distance_m(*a, *b) for a, b in zip(pts, pts[1:]))
    total = duration if speed is None else length / speed
    return lambda t: ow.position_on_route(pts, t, total)


def geo_check(closed, pos, locations) -> pd.DataFrame:
    """La regola congelata (hy.geo_check), applicata con la posizione di ogni fotogramma."""
    return pd.concat([hy.geo_check(closed.iloc[[i]], pos(t), locations) for i, t in enumerate(closed.t)])


# ---- database: zona 1 + locali di Piazza Bologna visti di GIORNO -------------------------------------
def build_reference(gt_day: pd.DataFrame, frames: dict, ref=REF, names=NAMES) -> pd.Series:
    from geovision_engine import Config
    base = ROOT / Config().ref_dir
    ref.mkdir(parents=True, exist_ok=True)
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        if not (ref / d.name).exists():
            os.symlink(d, ref / d.name)
    n = {}
    for poi, g in gt_day.groupby("poi"):
        fs = [f for r in g.itertuples() for f in frames[r.video] if r.da_secondo <= ow.time_of(f) <= r.a_secondo]
        if len(fs) > MAX_REF:
            fs = [fs[i] for i in np.linspace(0, len(fs) - 1, MAX_REF).round().astype(int)]
        (ref / poi).mkdir(exist_ok=True)
        for f in fs:
            if not (ref / poi / f.name).exists():
                os.symlink(f.resolve(), ref / poi / f.name)
        n[poi] = len(fs)
    z = pd.read_csv(ROOT / Config().names_csv)
    new = gt_day.drop_duplicates("poi")[["poi", "negozio"]].rename(columns={"poi": "poi_id", "negozio": "name"})
    new["keywords"] = new.name.str.lower()
    pd.concat([z, new]).to_csv(names, index=False)
    return pd.Series(n)


def engine(ref=None, names=None):
    """Motore con i modelli CONGELATI (fusione e open-set della zona 1); cambia solo il database."""
    from geovision_engine import Config, FusionModel, GeoVisionEngine, load_models
    cfg = Config() if ref is None else Config(ref_dir=str(Path(ref).relative_to(ROOT)),
                                              names_csv=str(Path(names).relative_to(ROOT)))
    eng = GeoVisionEngine(cfg, verbose=False)
    fus, ops, man, _ = load_models(eng.db, cfg)
    # il classificatore lavora su un candidato alla volta: con più locali cambia solo l'elenco
    eng.fusion, eng.openset, eng.manifest = FusionModel(fus.pipe, fus.use, eng.db.pois), ops, man
    eng.warmup()
    return eng


# ---- esecuzione e conteggio -----------------------------------------------------------------------
def map_branch(video, frames, osm, pos, filt, store):
    import geovision_read as gr
    T, _ = filt.apply(frames, gr.VariantOCR(hy.FROZEN["ocr_mappa"]).read(frames), store)
    pts = [pos(ow.time_of(f)) for f in frames[::10]]
    near = [min(ow.distance_m(a, b, *p) for p in pts) <= hy.FROZEN["raggio_candidati_osm_m"] for a, b in zip(osm.lat, osm.lon)]
    return ow.analyze(frames, T, osm[near].reset_index(drop=True), ow.MatchConfig(), position=pos)


def count(ann, gt_v, lk) -> pd.DataFrame:
    """Una riga per locale annotato nel video: annunciato? e al momento giusto?"""
    rows = []
    for poi, g in gt_v.groupby("poi"):
        e = hy.entity_of_poi(poi, lk)
        ts = ann[ann.entita == e].t.tolist()
        ok_t = any(a - TOL_S <= t <= b + TOL_S for t in ts for a, b in zip(g.da_secondo, g.a_secondo))
        rows.append({"poi": poi, "locale": g.negozio.iloc[0], "in_mappa": e.startswith("osm:"),
                     "trovato": int(bool(ts)), "trovato_al_momento": int(ok_t), "t_annuncio": ts})
    return pd.DataFrame(rows)


SYSTEMS = {"solo database": ("database", False), "solo mappa": ("mappa", False),
           "ibrido senza controllo GPS": ("ibrido", False), "IBRIDO CONGELATO": ("ibrido", True)}


def evaluate_video(video, closed, open_df, gt_v, lk, names, pos, locations):
    found, wrong, anns = [], [], []
    for lab, (rule, geo) in SYSTEMS.items():
        C = geo_check(closed, pos, locations) if geo else closed
        ann = hy.announce(C.t.values, hy.frame_labels(C, open_df, lk, rule, names))
        c = count(ann, gt_v, lk); c.insert(0, "sistema", lab); c.insert(0, "video", video); found.append(c)
        exp = hy.expected_entities(gt_v.poi.unique(), lk)
        for a in ann.itertuples():
            anns.append({"video": video, "sistema": lab, "t": a.t, "nome": a.nome, "fonte": a.fonte, "annotato": a.entita in exp})
        wrong.append({"video": video, "sistema": lab, "nomi_non_annotati": sorted(set(ann[~ann.entita.isin(exp)].nome))})
    return pd.concat(found), pd.DataFrame(wrong), pd.DataFrame(anns)


def write_protocol() -> dict:
    assert not RESULT.exists(), "il test è già stato fatto"
    assert hy.verify_frozen() == [], f"metodo cambiato: {hy.verify_frozen()}"
    gt = annotations(); lk = links(gt, osm_zone()); ev, dy = gt[gt.momento == "sera"], gt[gt.momento == "giorno"]
    rec = {"scritto": time.strftime("%Y-%m-%d %H:%M"), "metodo": "annotations/metodo_congelato.json",
           "scenari": {"A - negozi noti": "database = zona 1 + locali annotati di giorno; test = video di sera",
                       "B - strada mai vista": "database = sola zona 1; test = tutti i video"},
           "misura_principale": "scenario A, IBRIDO CONGELATO: locali annotati e annunciati almeno una volta nel video; "
                                "nomi annunciati non annotati in quel video",
           "misura_severa": f"annuncio entro {TOL_S:g} s dal tratto annotato",
           "nomi_non_annotati": "contano come sbagliati; si ricontrollano a mano e si riporta anche il conteggio corretto",
           "posizione": "percorso detto da chi ha filmato + mappa; non usa i secondi annotati. IMG_7003 e IMG_6958 a 1,2 m/s; "
                        "IMG_0005 a velocità costante fino a piazza Bologna; altri video: GPS di partenza",
           "percorsi": ROUTES, "max_fotogrammi_riferimento": MAX_REF,
           "locali_sera": sorted(ev.negozio.unique()), "nel_database": sorted(set(ev.negozio) & set(dy.negozio)),
           "in_mappa": sorted(n for p, n in zip(gt.poi, gt.negozio) if isinstance(lk.loc[p, "osm"], str) and n in set(ev.negozio)),
           "impronte": {str(f.relative_to(ROOT)): hy._sha(f) for f in [pb.GT, pb.GT2, ROOT / "geovision_sealed.py", hy.FROZEN_JSON]}}
    rec["in_mappa"] = sorted(set(rec["in_mappa"]))
    PROTOCOL.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    return rec


def run_test():
    import geovision_signs as gs
    if RESULT.exists():
        print("test già eseguito: non si rifà."); return pickle.loads(RESULT.read_bytes())
    rec = json.loads(PROTOCOL.read_text())
    assert hy.verify_frozen() == [], "il metodo è cambiato"
    assert all(hy._sha(ROOT / f) == h for f, h in rec["impronte"].items()), "dati o codice cambiati dopo il protocollo"
    gt, osm = annotations(), osm_zone(); lk = links(gt, osm); names = {}
    frames = {v: ow.extract_frames(pb.SRC / f"{v}.MOV") for v in DAY + EVENING}
    pos = {v: position_fn(v, ow.time_of(frames[v][-1])) for v in frames}
    day = gt[gt.momento == "giorno"]
    LOC = hy.db_locations()
    for poi, g in day.groupby("poi"):                 # posizione del locale = dov'era la camera di giorno
        LOC[poi] = tuple(np.mean([pos[r.video]((r.da_secondo + r.a_secondo) / 2) for r in g.itertuples()], 0))
    nref = build_reference(day, frames); print("riferimenti:", nref.to_dict(), flush=True)
    filt = gs.ShopFilter(hy.FROZEN["filtro"]["keep"]).fit(hy.FROZEN["filtro"]["gruppi_addestramento"]); store = gs.RegionEmbeddings()
    ocr, OPEN = ow.OCRCache(), {}
    for v in frames:
        t0 = time.time(); OPEN[v] = map_branch(v, frames[v], osm, pos[v], filt, store)[0]; print("mappa", v, round(time.time() - t0), "s", flush=True)
    out, closed = {}, {}
    for scen, eng, vids in [("A", engine(REF, NAMES), EVENING), ("B", engine(), DAY + EVENING)]:
        names = {**pd.read_csv(NAMES).set_index("poi_id").name.to_dict()}
        parts = []
        for v in vids:
            t0 = time.time(); C = hy.closed_branch(eng, v, frames[v], ocr.read(frames[v]), eng.db.view(), f"pb{scen}")
            closed[(scen, v)] = C; print("database", scen, v, round(time.time() - t0), "s", flush=True)
            parts.append(evaluate_video(v, C, OPEN[v], gt[gt.video == v], lk, names, pos[v], LOC))
        out[scen] = [pd.concat(x, ignore_index=True) for x in zip(*parts)]
    res = {"eseguito": time.strftime("%Y-%m-%d %H:%M"), "esiti": out, "mappa": OPEN, "database": closed, "gt": gt,
           "links": lk, "riferimenti": nref, "posizioni": LOC}
    RESULT.write_bytes(pickle.dumps(res))
    return res


def dry_run():
    """Solo zona 1 (sviluppo): stesso codice, database con un locale aggiunto da un video di giorno (Calzedonia)."""
    import geovision_signs as gs
    fr = {"IMG_9019": ow.extract_frames(hy.RAW["day1"] / "IMG_9019.MOV")}
    for v in ["IMG_9108", "IMG_9111"]:
        fr[v] = ow.extract_frames(hy.RAW["night1"] / f"{v}.MOV")
    ref, nm = OUT / "prova_reference", OUT / "prova_names.csv"
    g = pd.DataFrame([{"video": "IMG_9019", "poi": "Q99", "negozio": "Calzedonia", "da_secondo": 0, "a_secondo": 60}])
    print(build_reference(g, fr, ref, nm).to_dict())
    ocr = ow.OCRCache(); lk = hy.poi_links(); lk.loc["Q99", "osm"] = "Calzedonia"
    eng0 = engine(); C0 = hy.closed_branch(eng0, "IMG_9111", fr["IMG_9111"], ocr.read(fr["IMG_9111"]), eng0.db.view(), "prova0")
    old = pd.read_pickle(hy.CACHE / "closed_notte_IMG_9111.pkl")
    print("identico al notebook 08:", (C0.poi_scelto == old.poi_scelto).all(), float((C0.p_known - old.p_known).abs().max()))
    eng = engine(ref, nm); osm = ow.osm_pois([(41.8889, 12.5415)], radius_m=700)
    filt = gs.ShopFilter().fit(["esquilino_sanlorenzo", "via_ariosto", "zona2"]); store = gs.RegionEmbeddings()
    LOC = hy.db_locations(); LOC["Q99"] = LOC["P01"]; names = pd.read_csv(nm).set_index("poi_id").name.to_dict()
    for v, p, n in [("IMG_9108", "Q99", "Calzedonia"), ("IMG_9111", "P03", "Kebabone")]:
        gp = ow.read_video_gps(hy.RAW["night1"] / f"{v}.MOV"); pos = lambda t, gp=gp: (gp["lat"], gp["lon"])
        O = map_branch(v, fr[v], osm, pos, filt, store)[0]
        C = hy.closed_branch(eng, v, fr[v], ocr.read(fr[v]), eng.db.view(), "prova1")
        gt = pd.DataFrame([{"video": v, "poi": p, "negozio": n, "da_secondo": 0, "a_secondo": 60}])
        for x in evaluate_video(v, C, O, gt, lk, names, pos, LOC):
            print(x.to_string())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "prova": dry_run()
    elif cmd == "protocollo": print(json.dumps({k: v for k, v in write_protocol().items() if k != "percorsi"}, indent=1, ensure_ascii=False))
    elif cmd == "test": run_test(); print("fatto")
    else: print(__doc__)
