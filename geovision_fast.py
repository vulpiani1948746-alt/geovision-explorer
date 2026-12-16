"""GeoVision Explorer - annunci più rapidi (dopo il test finale).

NON modifica il metodo congelato né usa Piazza Bologna: parte dalle uscite dei due rami (notebook 08)
e cambia solo la regola che decide QUANDO dire il nome.

  congelata  stesso locale in >= 2 degli ultimi 4 fotogrammi (hy.announce)
  subito     come sopra, ma basta 1 fotogramma se il ramo che lo propone è molto sicuro (>= NOW)
  somma      come "congelata", ma si sommano anche gli indizi sotto soglia degli ultimi 4 fotogrammi
             (PROVATA E SCARTATA: introduce nomi sbagliati)

SCELTA (14/12/2026): regola "subito" con NOW = 0.90 e media temporale su 5 fotogrammi, come nel metodo
congelato. Ridurre la media a 3 fa guadagnare troppo poco (vedi geovision_fast_window.py). È una versione
successiva al test finale: il 9/10 di Piazza Bologna vale solo per la regola congelata.

Sicurezza: ramo database = p_known (open-set), ramo mappa = punteggio testo x distanza.
Il ritardo è misurato dall'inizio del video: nella zona 1 i video sono girati davanti al locale e non c'è
un'annotazione del momento in cui l'insegna entra nell'inquadratura.

  python geovision_fast.py     confronto su zona 1 (+ zona 2 di sera) -> results/annunci_rapidi.csv
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

import geovision_hybrid as hy
import geovision_openworld as ow

ROOT = hy.ROOT
NOW = 0.90                      # fissato prima di vedere i risultati
WINDOW, VOTES, COOLDOWN = 4, 2, 15.0
SUM_MIN, SUM_FLOOR = 1.4, 0.4   # solo per la regola scartata
OUT = ROOT / "results/annunci_rapidi.csv"


def evidence(closed, open_df, links, names, here=None, locations=None) -> list[tuple]:
    """Per fotogramma: (etichetta del metodo congelato o None, indizi). Ogni voce = (entità, sicurezza, nome, fonte)."""
    valid = hy.geo_check(closed, here, locations).accettato if locations else closed.accettato
    out = []
    for p, pk, ok, name, score in zip(closed.poi_scelto, closed.p_known, valid, open_df.pred, open_df.score):
        far = bool(locations) and here is not None and p in locations \
            and ow.distance_m(*here, *locations[p]) > hy.GEO_MAX_M
        db = None if far else (hy.entity_of_poi(p, links), float(pk), names.get(p, p), "database")
        mp = (hy.entity_of_osm(name), float(score), name, "mappa") if isinstance(name, str) else None
        out.append((db if ok else mp, [x for x in (db, mp) if x]))
    return out


def announce(times, ev, rule="subito", now=NOW, sum_min=SUM_MIN) -> pd.DataFrame:
    recent, last, ann = [], {}, []
    for t, (lab, clues) in zip(times, ev):
        strong = {}
        for e, s, *_ in clues:
            if s >= SUM_FLOOR:
                strong[e] = max(s, strong.get(e, 0))
        recent = (recent + [(lab[0] if lab else None, strong)])[-WINDOW:]
        say = None
        if lab and (sum(r[0] == lab[0] for r in recent) >= VOTES or (rule == "subito" and lab[1] >= now)):
            say = lab
        elif rule == "somma" and strong:
            best = max(strong, key=strong.get)
            seen = [r[1][best] for r in recent if best in r[1]]
            if len(seen) >= VOTES and sum(seen) >= sum_min:
                say = next(c for c in clues if c[0] == best)
        if say and t - last.get(say[0], -1e9) >= COOLDOWN:
            last[say[0]] = t
            ann.append({"t": t, "entita": say[0], "nome": say[2], "fonte": say[3]})
    return pd.DataFrame(ann, columns=["t", "entita", "nome", "fonte"])


# ---- dati di sviluppo (solo cache) -----------------------------------------------------------------
def load():
    import geovision_read as gr
    import geovision_signs as gs
    changed = hy.verify_frozen()
    assert not changed, f"metodo congelato cambiato: {changed}"
    streets = ["zona1", "esquilino_sanlorenzo", "via_ariosto", "zona2"]
    filt = {z: gs.ShopFilter().fit([s for s in streets if s != z]) for z in ("zona1", "zona2")}
    osm1, z2 = ow.osm_pois([(41.8889, 12.5415)], radius_m=700), (41.9074, 12.5181)
    osm2, ocr, store = ow.osm_pois([z2], radius_m=400), gr.VariantOCR("clahe"), gs.RegionEmbeddings()

    def map_branch(frames, zone, osm, centre, pos):
        c = ow.with_distance(osm, *centre); c = c[c.dist_m <= 250].reset_index(drop=True)
        T, _ = filt[zone].apply(frames, ocr.read(frames), store)
        return ow.analyze(frames, T, c, ow.MatchConfig(), position=pos)[0]

    cases = []
    for g in ow.ground_truth_videos(overrides=hy.OVR).itertuples():
        frames = ow.extract_frames(hy.RAW[g.sessione] / f"{g.video}.MOV")
        p = ow.read_video_gps(hy.RAW[g.sessione] / f"{g.video}.MOV"); pos = (p["lat"], p["lon"])
        M = map_branch(frames, "zona1", osm1, pos, pos)
        for scen, tag in (("noto", "giorno" if g.sessione == "day1" else "notte"), ("tolto", "tolto")):
            f = hy.CACHE / f"closed_{tag}_{g.video}.pkl"
            if f.exists():
                cases.append((scen, g.video, "giorno" if g.sessione == "day1" else "sera", g.poi.split("+"),
                              pd.read_pickle(f), M, pos))
    for v in ("IMG_6879", "IMG_6881"):                      # strada mai vista: il database deve tacere
        frames = sorted((ROOT / "results/advanced_demo/frames" / v if v == "IMG_6881" else ow.OUT_DIR / "frames" / v)
                        .glob("*.jpg"), key=ow.time_of)
        pos = z2 if v == "IMG_6879" else None               # GPS di IMG_6879 = centro della zona
        cases.append(("zona2", v, "sera", [], pd.read_pickle(hy.CACHE / f"closed_zona2_{v}.pkl"),
                      map_branch(frames, "zona2", osm2, z2, pos), pos))
    return cases


def compare(cases, gps=True) -> pd.DataFrame:
    links, loc = hy.poi_links(), hy.db_locations() if gps else None
    names = pd.read_csv(ROOT / "annotations/poi_names.csv").set_index("poi_id").name.to_dict()
    rows = []
    for scen, v, light, pois, C, M, pos in cases:
        ev, exp = evidence(C, M, links, names, pos, loc), hy.expected_entities(pois, links)
        allowed = {hy.entity_of_osm("Ortofrutta La Capitale")} if v == "IMG_9037" else set()
        for rule in ("congelata", "subito", "somma"):
            a = announce(C.t.values, ev, rule)
            first = a.drop_duplicates("entita").set_index("entita").t
            wrong = sorted(set(first.index) - exp - allowed)
            for e in sorted(exp) or [None]:
                rows.append({"scenario": scen, "video": v, "luce": light, "locale": e, "regola": rule,
                             "t_annuncio": first.get(e, np.nan), "altri_nomi": ", ".join(wrong)})
    return pd.DataFrame(rows)


def summary(R) -> pd.DataFrame:
    out = []
    base = R[R.regola == "congelata"].set_index(["scenario", "video", "locale"]).t_annuncio
    for rule, d in R.groupby("regola", sort=False):
        k = d[d.locale.notna()]; gain = (base - d.set_index(["scenario", "video", "locale"]).t_annuncio).dropna()
        n = lambda s: f"{k[k.scenario == s].t_annuncio.notna().sum()}/{(k.scenario == s).sum()}"
        w = lambda s: d[d.scenario == s].drop_duplicates("video").altri_nomi.str.split(", ").map(lambda x: len([y for y in x if y])).sum()
        out.append({"regola": rule, "noti": n("noto"), "tolti": n("tolto"), "altri nomi noti": w("noto"),
                    "altri nomi tolti": w("tolto"), "altri nomi zona2": w("zona2"), "anticipo medio (s)": round(gain.mean(), 2),
                    "annunci anticipati": f"{(gain > 0).sum()}/{len(gain)}", "ritardati": int((gain < 0).sum())})
    return pd.DataFrame(out)


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); pd.set_option("display.width", 200, "display.max_columns", 20)
    cases = load()
    links = hy.poi_links(); names = pd.read_csv(ROOT / "annotations/poi_names.csv").set_index("poi_id").name.to_dict(); loc = hy.db_locations()
    for _, v, _, _, C, M, pos in cases:                     # controllo: "congelata" = hy.announce
        old = hy.announce(C.t.values, hy.frame_labels(hy.geo_check(C, pos, loc), M, links, "ibrido", names))
        assert announce(C.t.values, evidence(C, M, links, names, pos, loc), "congelata").equals(old), v
    print("regola congelata riprodotta identica su", len(cases), "casi\n")
    R = compare(cases); R.to_csv(OUT, index=False)
    print("CON controllo GPS\n", summary(R).to_string(index=False))
    print("\nSENZA controllo GPS (prova di stress)\n", summary(compare(cases, gps=False)).to_string(index=False))
    print("\nscritto", OUT.relative_to(ROOT))
