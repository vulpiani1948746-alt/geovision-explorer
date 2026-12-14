"""GeoVision Explorer - prototipo "open world": nome del locale da insegna (OCR) + mappa (OpenStreetMap).

Idea: il sistema chiuso (notebook 02/03) può dare solo i nomi che ha nel database visivo. Qui i candidati
non vengono dal database ma dalla mappa: i POI con nome di OpenStreetMap vicini alla posizione GPS del
video. Il testo letto sull'insegna sceglie tra questi candidati; la distanza serve a sciogliere i casi
quasi uguali (es. "Solo Pizza" e "Non Solo Pizza").

Niente addestramento: OCR (EasyOCR, come nel resto del progetto) + confronto di testo + distanza.
Il ground truth delle annotazioni serve SOLO per la valutazione, mai per le decisioni.

Output in results/open_world/ (ignorato da git: contiene fotogrammi e cache).
"""
from __future__ import annotations

import json
import math
import re
import struct
import subprocess
import time
import unicodedata
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "open_world"
CACHE_DIR = OUT_DIR / "cache"

OVERPASS = ["https://overpass-api.de/api/interpreter",
            "https://overpass.private.coffee/api/interpreter",
            "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
USER_AGENT = "geovision-explorer-student-project"
POI_KEYS = ("shop", "amenity", "craft", "office", "tourism", "leisure")


def key_of(path) -> str:
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def time_of(path) -> float:
    m = re.search(r"_t([\d.]+)s\.", Path(path).name)
    return float(m.group(1)) if m else 0.0


# --------------------------------------------------------------------------------------------
# 1. GPS dai metadati del video (iPhone: com.apple.quicktime.location.ISO6709), senza exiftool
# --------------------------------------------------------------------------------------------
def _boxes(f, start, end):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        size, typ = struct.unpack(">I4s", f.read(8))
        hdr = 8
        if size == 1:
            size, hdr = struct.unpack(">Q", f.read(8))[0], 16
        elif size == 0:
            size = end - pos
        if size < hdr:
            return
        yield typ.decode("latin-1"), pos + hdr, pos + size
        pos += size


def _quicktime_keys(f, start, end) -> dict:
    """Legge le coppie chiave/valore di un box 'meta' QuickTime (keys + ilst)."""
    children = {t: (a, b) for t, a, b in _boxes(f, start, end)}
    if "keys" not in children:                      # alcune varianti hanno 4 byte di version/flags
        children = {t: (a, b) for t, a, b in _boxes(f, start + 4, end)}
    if "keys" not in children or "ilst" not in children:
        return {}
    a, b = children["keys"]
    f.seek(a + 4)
    n = struct.unpack(">I", f.read(4))[0]
    names = []
    for _ in range(n):
        size = struct.unpack(">I", f.read(4))[0]
        f.read(4)
        names.append(f.read(size - 8).decode("utf-8", "replace"))
    out = {}
    a, b = children["ilst"]
    for idx_raw, ia, ib in _boxes(f, a, b):
        idx = struct.unpack(">I", idx_raw.encode("latin-1"))[0]
        for t, da, db in _boxes(f, ia, ib):
            if t != "data" or not 1 <= idx <= len(names):
                continue
            f.seek(da)
            dtype = struct.unpack(">I", f.read(4))[0] & 0xFFFFFF
            f.read(4)
            raw = f.read(db - da - 8)
            if dtype == 1:
                val = raw.decode("utf-8", "replace")
            elif dtype == 23 and len(raw) == 4:
                val = struct.unpack(">f", raw)[0]
            elif dtype == 24 and len(raw) == 8:
                val = struct.unpack(">d", raw)[0]
            elif dtype in (21, 22) and len(raw) in (1, 2, 4, 8):
                val = int.from_bytes(raw, "big", signed=dtype == 21)
            else:
                val = raw
            out[names[idx - 1]] = val
    return out


def read_video_metadata(path) -> dict:
    """Metadati QuickTime del video (posizione, precisione, data, modello)."""
    path = Path(path)
    with open(path, "rb") as f:
        end = path.stat().st_size
        for t, a, b in _boxes(f, 0, end):
            if t != "moov":
                continue
            for t2, a2, b2 in _boxes(f, a, b):
                if t2 == "meta":
                    meta = _quicktime_keys(f, a2, b2)
                    if meta:
                        return meta
    return {}


def read_video_gps(path) -> dict | None:
    """{'lat','lon','alt','accuracy_m','date'} oppure None se il video non ha la posizione."""
    meta = read_video_metadata(path)
    loc = meta.get("com.apple.quicktime.location.ISO6709")
    if not isinstance(loc, str):
        return None
    m = re.match(r"([+-]\d+\.?\d*)([+-]\d+\.?\d*)([+-]\d+\.?\d*)?", loc)
    if not m:
        return None
    acc = meta.get("com.apple.quicktime.location.accuracy.horizontal")
    return {"lat": float(m.group(1)), "lon": float(m.group(2)),
            "alt": float(m.group(3)) if m.group(3) else None,
            "accuracy_m": float(acc) if isinstance(acc, (int, float, str)) and str(acc).strip() else None,
            "date": meta.get("com.apple.quicktime.creationdate"),
            "device": meta.get("com.apple.quicktime.model")}


# --------------------------------------------------------------------------------------------
# 2. Percorso (facoltativo): GeoJSON disegnato su geojson.io, posizione a velocità costante
# --------------------------------------------------------------------------------------------
def _xy(lat, lon, lat0):
    """Metri in un piano locale (equirettangolare: va bene per qualche km)."""
    return np.array([lon * 111320.0 * math.cos(math.radians(lat0)), lat * 110540.0])


def distance_m(lat1, lon1, lat2, lon2) -> float:
    return float(np.linalg.norm(_xy(lat1, lon1, lat1) - _xy(lat2, lon2, lat1)))


def load_route(geojson_path) -> list[tuple[float, float]]:
    """Prima LineString del file (coordinate GeoJSON: lon, lat) -> [(lat, lon), ...]."""
    gj = json.loads(Path(geojson_path).read_text())
    feats = gj["features"] if gj.get("type") == "FeatureCollection" else [gj]
    for ft in feats:
        geom = ft.get("geometry", ft)
        if geom.get("type") == "LineString":
            return [(lat, lon) for lon, lat, *_ in geom["coordinates"]]
    raise ValueError(f"{geojson_path}: nessuna LineString (disegna il percorso come linea)")


def position_on_route(route, t: float, duration: float) -> tuple[float, float]:
    """Posizione al tempo t supponendo velocità costante dall'inizio alla fine del percorso."""
    lat0 = route[0][0]
    pts = np.array([_xy(a, b, lat0) for a, b in route])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    target = np.clip(t / max(duration, 1e-6), 0, 1) * seg.sum()
    i = int(np.searchsorted(np.cumsum(seg), target))
    i = min(i, len(seg) - 1)
    before = seg[:i].sum()
    f = 0.0 if seg[i] == 0 else (target - before) / seg[i]
    (la1, lo1), (la2, lo2) = route[i], route[i + 1]
    return la1 + f * (la2 - la1), lo1 + f * (lo2 - lo1)


# --------------------------------------------------------------------------------------------
# 3. Candidati da OpenStreetMap (Overpass), con cache su disco
# --------------------------------------------------------------------------------------------
def _overpass(query: str, retries: int = 2) -> dict:
    last = None
    for _ in range(retries):
        for url in OVERPASS:
            try:
                req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": query}).encode(),
                                             headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=90) as r:
                    return json.loads(r.read().decode())
            except Exception as e:  # noqa: BLE001  (server occupato: si prova il successivo)
                last = e
        time.sleep(3)
    raise RuntimeError(f"Overpass non raggiungibile ({last}). Riprova tra qualche minuto: "
                       "una volta scaricati, i candidati restano in cache e non serve più la rete.")


def osm_pois(points: list[tuple[float, float]], radius_m: int = 400, refresh: bool = False) -> pd.DataFrame:
    """POI con nome entro radius_m da un punto o da una linea (lista di (lat, lon))."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    coords = ",".join(f"{la:.5f},{lo:.5f}" for la, lo in points)
    import hashlib
    cache = CACHE_DIR / f"osm_{radius_m}m_{hashlib.sha1(coords.encode()).hexdigest()[:12]}.json"
    if cache.exists() and not refresh:
        data = json.loads(cache.read_text())
    else:
        keys = "|".join(POI_KEYS)
        q = f'[out:json][timeout:60];nwr(around:{radius_m},{coords})["name"][~"^({keys})$"~"."];out center tags;'
        data = _overpass(q)
        data["_query"] = {"points": points, "radius_m": radius_m,
                          "downloaded": time.strftime("%Y-%m-%d %H:%M")}
        cache.write_text(json.dumps(data, ensure_ascii=False))
    rows = []
    for e in data["elements"]:
        t = e.get("tags", {})
        lat = e.get("lat", e.get("center", {}).get("lat"))
        lon = e.get("lon", e.get("center", {}).get("lon"))
        if lat is None:
            continue
        key = next((k for k in POI_KEYS if k in t), None)
        rows.append({"osm_id": f"{e['type'][0]}{e['id']}", "name": t["name"], "key": key,
                     "kind": t.get(key, ""), "lat": lat, "lon": lon,
                     "opening_hours": t.get("opening_hours"), "wheelchair": t.get("wheelchair"),
                     "cuisine": t.get("cuisine")})
    df = pd.DataFrame(rows).drop_duplicates("osm_id").reset_index(drop=True)
    df.attrs["downloaded"] = data.get("_query", {}).get("downloaded")
    return df


def with_distance(df: pd.DataFrame, lat: float, lon: float) -> pd.DataFrame:
    out = df.copy()
    out["dist_m"] = [distance_m(lat, lon, a, b) for a, b in zip(out.lat, out.lon)]
    return out.sort_values("dist_m").reset_index(drop=True)


KIND_IT = {"cafe": "bar", "bar": "bar", "pub": "pub", "restaurant": "ristorante", "fast_food": "fast food",
           "ice_cream": "gelateria", "bakery": "panetteria", "pastry": "pasticceria",
           "pharmacy": "farmacia", "bank": "banca", "books": "libreria", "library": "biblioteca",
           "copyshop": "copisteria", "supermarket": "supermercato", "convenience": "alimentari",
           "clothes": "abbigliamento", "shoes": "scarpe", "hairdresser": "parrucchiere",
           "tobacco": "tabaccheria", "optician": "ottica", "butcher": "macelleria", "deli": "gastronomia",
           "jewelry": "gioielleria", "electronics": "elettronica", "hardware": "ferramenta",
           "clinic": "studio medico", "university": "università", "estate_agent": "agenzia immobiliare"}


def kind_it(kind: str) -> str:
    return KIND_IT.get(kind, (kind or "").replace("_", " "))


# --------------------------------------------------------------------------------------------
# 4. Fotogrammi e OCR (EasyOCR, come nel notebook 02/03), con cache
# --------------------------------------------------------------------------------------------
def extract_frames(video, every: float = 0.5, side: int = 1280, out_dir=None,
                   max_seconds: float | None = None) -> list[Path]:
    """Un fotogramma ogni `every` secondi, 1280 px sul lato lungo, JPEG q90 (come prepare_rome.py)."""
    import cv2
    video = Path(video)
    out_dir = Path(out_dir or OUT_DIR / "frames" / video.stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"impossibile aprire {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, round(fps * every))
    paths = []
    for i in range(n):
        if not cap.grab():
            break
        if i % step:
            continue
        t = i / fps
        if max_seconds is not None and t > max_seconds:
            break
        p = out_dir / f"{video.stem}_t{t:06.2f}s.jpg"
        if not p.exists():
            ok, fr = cap.retrieve()
            if not ok:
                break
            h, w = fr.shape[:2]
            s = side / max(h, w)
            fr = cv2.resize(fr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(p), fr, [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(p)
    cap.release()
    return paths


class OCRCache:
    """[(testo, confidenza, box 4x2)] per fotogramma; file proprio in results/open_world/cache."""

    def __init__(self, langs=("en", "it"), device: str = "auto"):
        self.langs, self.device = list(langs), device
        self.file = CACHE_DIR / "ocr.json"
        self.data = {}
        if self.file.exists():
            d = json.loads(self.file.read_text())
            if d.get("langs") == self.langs:
                self.data = d["items"]
        self._reader = None

    @property
    def reader(self):
        if self._reader is None:
            import warnings
            import easyocr
            from baseline_visual import pick_device          # funzione già presente nel repository
            dev = pick_device() if self.device == "auto" else self.device
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._reader = easyocr.Reader(self.langs, gpu=dev != "cpu", verbose=False)
        return self._reader

    def read(self, paths, progress=None) -> list[list]:
        import warnings
        keys = [key_of(p) for p in paths]
        missing = [(k, p) for k, p in zip(keys, paths) if k not in self.data]
        for n, (k, p) in enumerate(missing, 1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = self.reader.readtext(str(p))
            self.data[k] = [[t, float(c), [[float(x), float(y)] for x, y in box]] for box, t, c in res]
            if progress:
                progress(n, len(missing))
            if n % 25 == 0 or n == len(missing):
                self.save()
        return [self.data[k] for k in keys]

    def save(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps({"langs": self.langs, "items": self.data}, ensure_ascii=False))


# --------------------------------------------------------------------------------------------
# 5. Testo letto -> candidato della mappa
# --------------------------------------------------------------------------------------------
STOP = {"il", "lo", "la", "i", "gli", "le", "l", "di", "del", "dello", "della", "dei", "degli", "delle",
        "da", "dai", "dal", "dalla", "e", "ed", "a", "al", "alla", "in", "the", "of", "and", "s", "srl", "snc"}
# Parole che compaiono in moltissime insegne: valgono poco da sole
GENERIC = {"bar", "caffe", "cafe", "caffetteria", "pizza", "pizzeria", "ristorante", "trattoria", "osteria",
           "gelateria", "pasticceria", "patisserie", "tabacchi", "tabaccheria", "roma", "italia", "italiano",
           "libreria", "libri", "farmacia", "centro", "copie", "copy", "shop", "store", "market", "food",
           "fast", "snack", "pub", "house", "supermercato", "alimentari", "gastronomia", "parrucchiere",
           "hair", "ottica", "banca", "bank", "biblioteca", "universita", "universitaria", "sushi", "kebab",
           "panini", "pane", "vino", "vini", "studio", "agenzia", "immobiliare", "point", "express"}


def normalize(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode()
    s = s.lower().replace("&", " e ")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


def tokens(s: str) -> list[str]:
    return [w for w in normalize(s).split() if w not in STOP]


def token_weight(w: str) -> float:
    """Parole generiche o di 1-2 caratteri (es. la "C" di "Mister C.") valgono poco e non bastano da sole."""
    return 0.25 if (w in GENERIC or len(w) <= 2) else 1.0


# Parole generiche -> tipo di locale: se il nome non si legge, si può almeno dire "un bar"
CATEGORY_WORDS = {"bar": "bar", "caffe": "bar", "cafe": "bar", "caffetteria": "bar", "pizza": "pizzeria",
                  "pizzeria": "pizzeria", "ristorante": "ristorante", "trattoria": "ristorante",
                  "osteria": "ristorante", "gelateria": "gelateria", "pasticceria": "pasticceria",
                  "patisserie": "pasticceria", "tabacchi": "tabaccheria", "tabaccheria": "tabaccheria",
                  "farmacia": "farmacia", "libreria": "libreria", "sushi": "ristorante sushi",
                  "kebab": "kebab", "supermercato": "supermercato", "alimentari": "alimentari",
                  "gastronomia": "gastronomia", "parrucchiere": "parrucchiere", "ottica": "ottica",
                  "banca": "banca", "panini": "paninoteca", "pub": "pub"}


def categories_in(ocr_items, min_conf: float = 0.5) -> list[str]:
    out = []
    for t, c, _ in ocr_items:
        if c >= min_conf:
            out += [CATEGORY_WORDS[w] for w in normalize(t).split() if w in CATEGORY_WORDS]
    return list(dict.fromkeys(out))


@dataclass
class MatchConfig:
    min_conf: float = 0.2        # confidenza EasyOCR minima per usare una scritta
    token_sim: int = 80          # rapidfuzz.ratio minimo parola letta / parola del nome (6+ lettere)
    token_sim_short: int = 90    # idem per parole di 3-5 lettere
    generic_names_by_text: bool = False  # nomi fatti solo di parole generiche ("Snack Bar"): non dal testo
    sigma_m: float = 50.0        # incertezza della posizione (prior gaussiano sulla distanza)
    w_dist: float = 0.6          # quanto la distanza può abbassare il punteggio (0 = solo testo)
    tau: float = 0.5             # punteggio minimo per dire un nome in un fotogramma
    window: int = 4              # fotogrammi considerati per l'annuncio (4 x 0,5 s = 2 s)
    min_votes: int = 2           # quante volte deve vincere lo stesso locale nella finestra
    cooldown_s: float = 15.0     # non ripetere lo stesso locale prima di N secondi


class NameMatcher:
    """Punteggio testo (0-1) di ogni candidato OSM rispetto alle scritte lette in un fotogramma."""

    def __init__(self, cands: pd.DataFrame, cfg: MatchConfig | None = None):
        self.cfg = cfg or MatchConfig()
        self.cands = cands.reset_index(drop=True)
        self.toks = [tokens(n) for n in self.cands.name]

    def _token_match(self, w: str, item_toks: list[list[str]]) -> tuple[float, list[int]]:
        """Somiglianza della parola w del nome con le scritte lette + indici delle scritte che la contengono."""
        from rapidfuzz import fuzz
        best, where = 0.0, []
        for i, ts in enumerate(item_toks):
            if len(w) <= 2:
                s = 1.0 if w in ts else 0.0
            else:
                s = max((fuzz.ratio(w, t) for t in ts if len(t) >= 2), default=0) / 100
                # parole corte: soglia più alta ("iper" non deve combaciare con "per")
                thr = self.cfg.token_sim if len(w) >= 6 else self.cfg.token_sim_short
                s = s if s >= thr / 100 else 0.0
                cat = "".join(ts)
                # parole attaccate ("PIZZADAICINQUE"): solo se la scritta è lunga almeno quanto la parola
                if not s and len(w) >= 5 and len(cat) >= len(w) and fuzz.partial_ratio(w, cat) >= 90:
                    s = 0.9
            if s > 0:
                where.append(i)
                best = max(best, s)
        return best, where

    def frame_scores(self, ocr_items) -> tuple[np.ndarray, list[list[int]]]:
        """Punteggio testo per candidato + indici (in ocr_items) delle scritte che hanno contribuito."""
        idx = [i for i, (t, c, _) in enumerate(ocr_items) if c >= self.cfg.min_conf and normalize(t)]
        scores = np.zeros(len(self.cands))
        used = [[] for _ in range(len(self.cands))]
        if not idx:
            return scores, used
        item_toks = [normalize(ocr_items[i][0]).split() for i in idx]
        for j, toks in enumerate(self.toks):
            if not toks:
                continue
            ws = np.array([token_weight(w) for w in toks])
            res = [self._token_match(w, item_toks) for w in toks]
            ms = np.array([r[0] for r in res])
            distinctive = ws == 1.0
            if distinctive.any():
                if not (ms[distinctive] > 0).any():        # serve almeno una parola non generica
                    continue
            elif self.cfg.generic_names_by_text is False or not (ms > 0).all():
                continue                                   # "Bar Gastronomia": il testo da solo non lo identifica
            scores[j] = float((ws * ms).sum() / ws.sum())
            used[j] = sorted({idx[i] for _, where in res for i in where})
        return scores, used


def distance_prior(dist_m, sigma_m: float) -> np.ndarray:
    return np.exp(-0.5 * (np.asarray(dist_m, float) / sigma_m) ** 2)


def sign_like_unmatched(ocr_items, min_conf=0.5, min_letters=4) -> list[str]:
    """Scritte ben lette che non sono solo parole generiche: candidate a 'locale non in mappa'."""
    out = []
    for t, c, _ in ocr_items:
        if c < min_conf:
            continue
        toks = tokens(t)
        if sum(len(w) for w in toks) >= min_letters and any(w not in GENERIC and not w.isdigit() for w in toks):
            out.append(t)
    return out


# --------------------------------------------------------------------------------------------
# 6. Analisi di un video: decisione per fotogramma + annunci (finestra temporale causale)
# --------------------------------------------------------------------------------------------
def side_of(boxes, width: int) -> str:
    if not boxes:
        return "davanti"
    xs = [np.mean([p[0] for p in b]) for b in boxes]
    x = float(np.mean(xs)) / max(width, 1)
    return "a sinistra" if x < 0.33 else ("a destra" if x > 0.67 else "davanti")


def analyze(frames: list[Path], ocr: list[list], cands: pd.DataFrame, cfg: MatchConfig | None = None,
            position=None, use_text=True, use_distance=True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """frames + OCR -> (tabella per fotogramma, annunci).

    position: None (zona nota, nessuna posizione) | (lat, lon) | funzione t -> (lat, lon).
    use_text=False con use_distance=True è la baseline "il locale più vicino".
    """
    import cv2
    cfg = cfg or MatchConfig()
    matcher = NameMatcher(cands, cfg)
    width = None
    rows, ann, recent, last_said = [], [], [], {}
    recent_cat = []
    for p, items in zip(frames, ocr):
        t = time_of(p)
        if width is None:
            im = cv2.imread(str(p))
            width = im.shape[1] if im is not None else 1280
        if use_text:
            text_s, used = matcher.frame_scores(items)
        else:
            text_s, used = np.ones(len(cands)), [[] for _ in range(len(cands))]
        pos = position(t) if callable(position) else position
        if pos is not None and use_distance:
            d = np.array([distance_m(pos[0], pos[1], a, b) for a, b in zip(cands.lat, cands.lon)])
            prior = distance_prior(d, cfg.sigma_m)
            final = text_s * ((1 - cfg.w_dist) + cfg.w_dist * prior) if use_text else prior
        else:
            d = np.full(len(cands), np.nan)
            final = text_s
        j = int(np.argmax(final)) if len(final) else -1
        ok = j >= 0 and final[j] >= (cfg.tau if use_text else 0)
        boxes = [items[i][2] for i in used[j]] if ok and use_text else []
        unmatched = [] if ok else sign_like_unmatched(items)
        cats = [] if ok else categories_in(items)
        rows.append({"frame": p.name, "t": t, "pred": cands.name[j] if ok else None,
                     "osm_id": cands.osm_id[j] if ok else None, "score": float(final[j]) if j >= 0 else 0.0,
                     "text_score": float(text_s[j]) if j >= 0 else 0.0,
                     "dist_m": float(d[j]) if ok and not np.isnan(d[j]) else None,
                     "side": side_of(boxes, width) if ok else None,
                     "letto": " | ".join(t_ for t_, c, _ in items if c >= cfg.min_conf),
                     "non_in_mappa": " | ".join(unmatched) or None,
                     "categorie": " | ".join(cats) or None, "_boxes": boxes})
        recent.append(rows[-1]["osm_id"] if ok else None)
        recent = recent[-cfg.window:]
        recent_cat.append(cats)
        recent_cat = recent_cat[-cfg.window:]
        if ok:
            votes = sum(r == cands.osm_id[j] for r in recent)
            if votes >= cfg.min_votes and t - last_said.get(cands.osm_id[j], -1e9) >= cfg.cooldown_s:
                last_said[cands.osm_id[j]] = t
                c = cands.iloc[j]
                phrase = f"{rows[-1]['side'].capitalize()}: {c['name']}, {kind_it(c['kind'])}"
                if isinstance(c.get("opening_hours"), str):
                    phrase += f". Orari: {c['opening_hours']}"
                ann.append({"t": t, "tipo": "nome", "name": c["name"], "kind": kind_it(c["kind"]),
                            "osm_id": c["osm_id"], "side": rows[-1]["side"], "score": rows[-1]["score"],
                            "dist_m": rows[-1]["dist_m"], "frase": phrase, "frame": p.name})
        elif cats and not any(recent):
            # nessun nome nella finestra: si annuncia almeno il tipo di locale letto sull'insegna
            cat = cats[0]
            votes = sum(cat in cs for cs in recent_cat)
            if votes >= cfg.min_votes and t - last_said.get("cat:" + cat, -1e9) >= cfg.cooldown_s:
                last_said["cat:" + cat] = t
                cb = [b for tt, c, b in items if c >= 0.5 and any(CATEGORY_WORDS.get(w) == cat
                                                                  for w in normalize(tt).split())]
                side = side_of(cb, width)
                ann.append({"t": t, "tipo": "categoria", "name": None, "kind": cat, "osm_id": None,
                            "side": side, "score": None, "dist_m": None,
                            "frase": f"{side.capitalize()}: un locale di tipo {cat} (nome non letto)",
                            "frame": p.name})
    return pd.DataFrame(rows), pd.DataFrame(ann, columns=["t", "tipo", "name", "kind", "osm_id", "side",
                                                          "score", "dist_m", "frase", "frame"])


# --------------------------------------------------------------------------------------------
# 7. Valutazione con le annotazioni (solo dopo l'inferenza)
# --------------------------------------------------------------------------------------------
def ground_truth(video_stem: str, segments_csv="annotations/rome_zone2.csv",
                 osm_csv="annotations/osm_matches.csv", overrides: dict | None = None) -> pd.DataFrame:
    """Segmenti annotati del video con il nome OSM atteso (None = locale non in mappa)."""
    seg = pd.read_csv(ROOT / segments_csv)
    seg = seg[seg.file.str.startswith(video_stem) & (seg.type == "video_segment")].copy()
    osm = pd.read_csv(ROOT / osm_csv).set_index("poi_id")
    exp = []
    for pid in seg.poi_id:
        if overrides and pid in overrides:
            exp.append(overrides[pid])
        elif pid in osm.index and osm.loc[pid, "on_osm"] == "yes":
            exp.append(osm.loc[pid, "osm_name"])
        else:
            exp.append(None)
    seg["osm_atteso"] = exp
    return seg[["poi_id", "poi_name", "t_start", "t_end", "osm_atteso", "notes"]].reset_index(drop=True)


def evaluate(frames_df: pd.DataFrame, ann: pd.DataFrame, gt: pd.DataFrame,
             slack_after: float = 2.0) -> tuple[pd.DataFrame, dict]:
    """Per segmento: annuncio giusto? sbagliato? Per fotogramma: giusto / sbagliato / nessun nome."""
    if "tipo" in ann:
        ann = ann[ann.tipo == "nome"]
    seg_rows, fr = [], []
    for _, s in gt.iterrows():
        if s.poi_id in ("MULTI",):
            continue
        in_seg = frames_df[(frames_df.t >= s.t_start) & (frames_df.t <= s.t_end)]
        a_in = ann[(ann.t >= s.t_start) & (ann.t <= s.t_end + slack_after)]
        exp = s.osm_atteso
        exp_n = normalize(exp) if isinstance(exp, str) else None
        names = [normalize(n) for n in a_in.name]
        if exp_n:
            esito = "annunciato giusto" if exp_n in names else ("annuncio sbagliato" if names else "nessun annuncio")
        else:
            esito = "annuncio sbagliato" if names else "giusto: nessun nome (non in mappa)"
        for _, r in in_seg.iterrows():
            pn = normalize(r.pred) if isinstance(r.pred, str) else None
            fr.append({"poi_id": s.poi_id, "atteso": exp, "esito": (
                ("giusto" if pn == exp_n else ("nessun nome" if pn is None else "sbagliato")) if exp_n
                else ("giusto (nessun nome)" if pn is None else "sbagliato"))})
        seg_rows.append({"poi_id": s.poi_id, "locale": s.poi_name, "t": f"{s.t_start:g}-{s.t_end:g} s",
                         "nome OSM atteso": exp or "(non in mappa)", "annunci nel segmento": ", ".join(a_in.name),
                         "esito": esito})
    seg_df = pd.DataFrame(seg_rows)
    fr_df = pd.DataFrame(fr)
    summary = {}
    if len(fr_df):
        on = fr_df[fr_df.atteso.notna()]
        summary = {"fotogrammi (locali in mappa)": len(on),
                   "giusti": int((on.esito == "giusto").sum()),
                   "sbagliati": int((on.esito == "sbagliato").sum()),
                   "nessun nome": int((on.esito == "nessun nome").sum())}
        summary["accuratezza fotogramma"] = round(summary["giusti"] / max(len(on), 1), 3)
    if len(seg_df):
        on_s = seg_df[seg_df["nome OSM atteso"] != "(non in mappa)"]
        summary["segmenti in mappa annunciati giusti"] = f"{(on_s.esito == 'annunciato giusto').sum()}/{len(on_s)}"
        summary["annunci sbagliati nei segmenti"] = int((seg_df.esito == "annuncio sbagliato").sum())
    return seg_df, summary


def ground_truth_videos(csvs=("annotations/rome_day1.csv", "annotations/rome_night1.csv"),
                        osm_csv="annotations/osm_matches.csv", overrides: dict | None = None) -> pd.DataFrame:
    """Zona 1: un'etichetta per video intero. MULTI -> più locali (dal campo poi_name, es. 'P10+P12').

    overrides: {poi_id: nome OSM} per correggere osm_matches.csv senza modificarlo.
    """
    osm = pd.read_csv(ROOT / osm_csv).set_index("poi_id")
    overrides = overrides or {}

    def osm_name(p):
        if p in overrides:
            return overrides[p]
        return osm.loc[p, "osm_name"] if p in osm.index and osm.loc[p, "on_osm"] == "yes" else None

    rows = []
    for f in csvs:
        df = pd.read_csv(ROOT / f)
        for _, r in df[df.type == "video"].iterrows():
            pids = re.findall(r"P\d+", r.poi_name) if r.poi_id == "MULTI" else [r.poi_id]
            on = [osm_name(p) for p in pids if osm_name(p)]
            off = [p for p in pids if not osm_name(p)]
            rows.append({"video": Path(r.file).stem, "sessione": r.session, "poi": "+".join(pids),
                         "locale": r.poi_name, "osm_attesi": on, "non_in_mappa": off, "note": r.notes})
    return pd.DataFrame(rows)


def evaluate_video(ann: pd.DataFrame, expected: list[str]) -> dict:
    """Nomi annunciati in tutto il video contro i nomi OSM attesi."""
    names = list(dict.fromkeys(ann[ann.tipo == "nome"].name)) if len(ann) else []
    exp = {normalize(e) for e in expected}
    got = {normalize(n) for n in names}
    return {"annunciati": ", ".join(names) or "-", "giusti": len(exp & got), "attesi": len(exp),
            "altri nomi": len(got - exp),
            "categorie": ", ".join(dict.fromkeys(ann[ann.tipo == "categoria"].kind)) if len(ann) else ""}


# --------------------------------------------------------------------------------------------
# 8. Voce (macOS `say`)
# --------------------------------------------------------------------------------------------
def speak_to_file(text: str, out_path, voice: str = "Alice") -> Path | None:
    """Sintesi vocale con il comando `say` di macOS (voce italiana Alice). None se non disponibile."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(["say", "-v", voice, "-o", str(out_path), "--data-format=LEI16@22050", text],
                       check=True, capture_output=True, timeout=60)
        return out_path
    except Exception:  # noqa: BLE001
        return None
