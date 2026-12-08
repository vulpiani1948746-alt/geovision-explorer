"""GeoVision Explorer - motore di inferenza (usato dal notebook 03 e da run_advanced_demo.py).

Pipeline su un video NUOVO (nessun ground truth, nessun CSV di predizioni):

    video -> fotogrammi ogni `every` secondi (stessa estrazione di prepare_rome.py: 1280 px, JPEG q90)
          -> CLIP + DINOv2 (embedding pre-addestrati, nessun riaddestramento)
          -> EasyOCR (ogni `ocr_every` fotogrammi analizzati)
          -> confronto con il database (foto + frame di giorno, scoring "centered")
          -> candidati = top-5 CLIP U top-5 DINOv2 U top-1 OCR, verifica SIFT + RANSAC
          -> fusione adattiva (regressione logistica del notebook 02, sezione 14)
          -> aggregazione temporale causale sugli ultimi N fotogrammi (sezione 15)
          -> rifiuto open-set ("Locale sconosciuto")
          -> predizione, confidenza e indizi usati, fotogramma per fotogramma e per l'intero video.

Le funzioni di scoring riproducono esattamente quelle del notebook 02 (sim_centered, per_locale,
candidati_inlier, feature, decidi, liscia), ma lavorano su un fotogramma alla volta, così la stessa
funzione serve sia alla valutazione offline sia al video in tempo (quasi) reale.

Tutti i file prodotti finiscono in results/advanced_demo/. Le cache esistenti in data/ e results/
vengono solo LETTE, mai modificate o cancellate.
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import re
import tempfile
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "results" / "advanced_demo"
CACHE_DIR = OUT_DIR / "cache"
MODEL_DIR = OUT_DIR / "models"

UNKNOWN = "UNKNOWN"
UNKNOWN_NAME = "Locale sconosciuto"

# Cache del notebook 02 (solo lettura). Sono state calcolate con gli stessi modelli e gli stessi
# parametri usati qui (celle 12, 46, 89, 95 del notebook 02).
LEGACY_CLIP = ["data/cache_rome_night.pt", "data/cache_rome_dayframes.pt"]
LEGACY_DINO = ["data/cache_dino.pt"]
LEGACY_OCR = ["results/ocr_cache.json", "results/ocr_cache_night.json"]
LEGACY_INL_DAY = "data/cache_inl_day_dino.json"      # database = solo foto, query = frame di giorno
LEGACY_INL_NIGHT = "data/cache_inl_night_dino.json"  # database = foto + frame di giorno, query = sera

warnings.filterwarnings("ignore", category=RuntimeWarning)   # avvisi numerici innocui di numpy su macOS


# --------------------------------------------------------------------------------------------
# Configurazione
# --------------------------------------------------------------------------------------------
@dataclass
class Config:
    ref_dir: str = "data/rome_reference"        # foto di riferimento (una cartella per locale)
    day_dir: str = "data/rome_test"             # frame dei video di giorno, aggiunti al database
    names_csv: str = "annotations/poi_names.csv"
    clip_arch: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    dino_arch: str = "vit_base_patch14_dinov2.lvd142m"
    ocr_langs: tuple = ("en", "it")
    ocr_min_sim: float = 0.8                    # rapidfuzz: somiglianza minima parola letta / parola chiave
    top_k: int = 5                              # candidati da CLIP e da DINOv2
    m_ref: int = 3                              # riferimenti per candidato verificati con RANSAC
    max_ransac_candidates: int | None = None    # None = tutti i candidati (come nel notebook 02)
    sift_features: int = 2000
    sift_side: int = 1024
    ratio: float = 0.75
    min_matches: int = 8
    ransac_px: float = 5.0
    n_temporal: int = 5                         # fissato a priori nel notebook 02 (2,5 s a 0,5 s/frame)
    frame_side: int = 1280                      # come prepare_rome.py
    jpeg_quality: int = 90
    every: float = 0.5                          # secondi tra due fotogrammi analizzati
    ocr_every: int = 1                          # OCR su 1 fotogramma ogni k (gli altri riusano l'ultimo)
    device: str = "auto"                        # auto | mps | cuda | cpu
    loc_min_conf: float = 0.3                   # confidenza OCR minima per localizzare un'insegna
    threads: int = 6                            # thread per SIFT/RANSAC in batch

    def model_signature(self) -> dict:
        return {"clip": f"{self.clip_arch}/{self.clip_pretrained}", "dino": self.dino_arch,
                "ocr": "easyocr:" + "+".join(self.ocr_langs)}


def key_of(path) -> str:
    """Percorso relativo alla root del progetto (le cache usano queste chiavi, come nel notebook 02)."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def abs_of(key: str) -> Path:
    p = Path(key)
    return p if p.is_absolute() else ROOT / p


def video_of(key: str):
    """'IMG_9120_t003.50s.jpg' -> 'IMG_9120'; le foto restituiscono None."""
    name = Path(key).name
    return name.split("_t")[0] if re.search(r"_t[\d.]+s\.", name) else None


def time_of(key: str) -> float:
    m = re.search(r"_t([\d.]+)s\.", Path(key).name)
    return float(m.group(1)) if m else 0.0


def load_names(cfg: Config) -> dict:
    return pd.read_csv(abs_of(cfg.names_csv)).set_index("poi_id")["name"].to_dict()


def library_versions() -> dict:
    out = {"python": platform.python_version()}
    for mod in ["numpy", "torch", "open_clip", "timm", "easyocr", "cv2", "sklearn", "joblib", "pandas"]:
        try:
            m = __import__(mod)
            out[mod] = getattr(m, "__version__", "?")
        except Exception:
            out[mod] = None
    return out


def check_dependencies() -> pd.DataFrame:
    """Tabella delle dipendenze: quali ci sono, con che versione, a cosa servono."""
    need = [("torch", "CLIP/DINOv2", True), ("open_clip", "CLIP", True), ("timm", "DINOv2", True),
            ("easyocr", "OCR", True), ("rapidfuzz", "OCR fuzzy", True), ("cv2", "video, SIFT/RANSAC", True),
            ("sklearn", "fusione, open-set", True), ("joblib", "salvataggio modelli", True),
            ("PIL", "rendering", True), ("matplotlib", "grafici", True), ("ipywidgets", "demo interattiva", False)]
    rows = []
    for mod, use, required in need:
        try:
            m = __import__(mod)
            rows.append({"modulo": mod, "versione": getattr(m, "__version__", "ok"), "serve per": use,
                         "obbligatorio": required, "presente": True})
        except Exception as e:  # noqa: BLE001
            rows.append({"modulo": mod, "versione": None, "serve per": use, "obbligatorio": required,
                         "presente": False, "errore": str(e)[:80]})
    return pd.DataFrame(rows)


def pick_device(pref: str = "auto") -> str:
    from baseline_visual import pick_device as _pick   # funzione già presente nel repository
    if pref and pref != "auto":
        return pref
    return _pick()


def _sha1(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


# --------------------------------------------------------------------------------------------
# Modelli pre-addestrati (caricati solo quando servono)
# --------------------------------------------------------------------------------------------
class Encoders:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = pick_device(cfg.device)
        self._clip = self._dino = self._ocr = None

    @property
    def clip(self):
        if self._clip is None:
            import open_clip
            model, _, preprocess = open_clip.create_model_and_transforms(self.cfg.clip_arch,
                                                                         pretrained=self.cfg.clip_pretrained)
            self._clip = (model.to(self.device).eval(), preprocess)
        return self._clip

    @property
    def dino(self):
        if self._dino is None:
            import timm
            model = timm.create_model(self.cfg.dino_arch, pretrained=True, num_classes=0, img_size=224)
            model = model.to(self.device).eval()
            tf = timm.data.create_transform(**timm.data.resolve_data_config({"input_size": (3, 224, 224)},
                                                                            model=model))
            self._dino = (model, tf)
        return self._dino

    @property
    def ocr(self):
        if self._ocr is None:
            import easyocr
            self._ocr = easyocr.Reader(list(self.cfg.ocr_langs), gpu=self.device != "cpu", verbose=False)
        return self._ocr

    def _embed(self, images, model, tf, encode):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(images), 32):
                x = torch.stack([tf(im.convert("RGB")) for im in images[i:i + 32]]).to(self.device)
                f = encode(model, x).float().cpu()
                out.append(f / f.norm(dim=-1, keepdim=True))
        return torch.cat(out)

    def embed_clip(self, images):
        m, tf = self.clip
        return self._embed(images, m, tf, lambda mm, x: mm.encode_image(x))

    def embed_dino(self, images):
        m, tf = self.dino
        return self._embed(images, m, tf, lambda mm, x: mm(x))

    def read_text(self, path) -> list:
        """EasyOCR su un file (come nel notebook 02): [(testo, confidenza, box 4x2)]."""
        with warnings.catch_warnings():               # avviso innocuo di torch (pin_memory su MPS)
            warnings.simplefilter("ignore")
            res = self.ocr.readtext(str(path))
        return [(t, float(c), [[float(x), float(y)] for x, y in box]) for box, t, c in res]


# --------------------------------------------------------------------------------------------
# Cache (embedding, OCR, inlier): leggono le cache del notebook 02 e scrivono SOLO nelle proprie
# --------------------------------------------------------------------------------------------
class EmbeddingStore:
    """Embedding L2-normalizzati indicizzati per percorso. Importa le cache del notebook 02."""

    def __init__(self, kind: str, cfg: Config, encoders: Encoders | None):
        import torch
        self.kind, self.cfg, self.enc = kind, cfg, encoders
        self.model_id = cfg.model_signature()[kind]
        self.file = CACHE_DIR / f"emb_{kind}.pt"
        self.data = {}
        if self.file.exists():
            d = torch.load(self.file)
            if d.get("model") == self.model_id:
                self.data = dict(zip(d["paths"], d["E"]))
            else:
                print(f"[cache] {self.file.name}: modello diverso ({d.get('model')}), la ignoro")
        self._import_legacy()

    def _import_legacy(self):
        import torch
        files = LEGACY_CLIP if self.kind == "clip" else LEGACY_DINO
        for f in files:
            p = ROOT / f
            if not p.exists():
                continue
            try:
                d = torch.load(p)
                if self.kind == "clip":
                    E = torch.cat([d["R"], d["T"], d["U"]]) if "R" in d else d["FD"]
                else:
                    E = torch.cat([d["ref"], d["fd"], d["test"], d["unk"]])
                if len(E) != len(d["paths"]):
                    continue
                for k, e in zip(d["paths"], E):
                    self.data.setdefault(k, e)
            except Exception as e:  # noqa: BLE001
                print(f"[cache] {f} non leggibile ({e}); ricalcolo gli embedding necessari")

    def get(self, keys):
        import torch
        from PIL import Image
        missing = [k for k in dict.fromkeys(keys) if k not in self.data]
        if missing:
            if self.enc is None:
                raise RuntimeError(f"{len(missing)} embedding {self.kind} mancanti e nessun modello caricato")
            fn = self.enc.embed_clip if self.kind == "clip" else self.enc.embed_dino
            for i in range(0, len(missing), 64):
                part = missing[i:i + 64]
                E = fn([Image.open(abs_of(k)) for k in part])
                self.data.update(zip(part, E))
            self.save()
        return torch.stack([self.data[k] for k in keys])

    def save(self):
        import torch
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        keys = list(self.data)
        torch.save({"model": self.model_id, "paths": keys, "E": torch.stack([self.data[k] for k in keys])},
                   self.file)


class OCRStore:
    """Testo letto da EasyOCR: [(testo, confidenza)] per immagine (+ box per i nuovi fotogrammi)."""

    def __init__(self, cfg: Config, encoders: Encoders | None):
        self.cfg, self.enc = cfg, encoders
        self.file = CACHE_DIR / "ocr_extra.json"
        self.data, self.boxes = {}, {}
        for f in LEGACY_OCR:
            p = ROOT / f
            if p.exists():
                try:
                    self.data.update({k: [tuple(x[:2]) for x in v] for k, v in json.loads(p.read_text()).items()})
                except Exception as e:  # noqa: BLE001
                    print(f"[cache] {f} non leggibile ({e})")
        if self.file.exists():
            d = json.loads(self.file.read_text())
            if d.get("langs") == list(cfg.ocr_langs):
                for k, v in d["items"].items():
                    self.data[k] = [tuple(x[:2]) for x in v]
                    self.boxes[k] = [x[2] for x in v if len(x) > 2]

    def get(self, keys, save=True):
        missing = [k for k in dict.fromkeys(keys) if k not in self.data]
        for n, k in enumerate(missing, 1):
            res = self.enc.read_text(abs_of(k))
            self.data[k] = [(t, c) for t, c, _ in res]
            self.boxes[k] = [b for _, _, b in res]
            if save and (n % 25 == 0 or n == len(missing)):
                self.save()
        return [self.data[k] for k in keys]

    def put(self, key, res):
        self.data[key] = [(t, c) for t, c, _ in res]
        self.boxes[key] = [b for _, _, b in res]

    def save(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        own = {k: [list(tc) + ([self.boxes[k][i]] if k in self.boxes and i < len(self.boxes[k]) else [])
                   for i, tc in enumerate(v)]
               for k, v in self.data.items() if k in self.boxes}
        self.file.write_text(json.dumps({"langs": list(self.cfg.ocr_langs), "items": own}, ensure_ascii=False))


class SiftVerifier:
    """Verifica geometrica come la funzione `verifica` del notebook 02 (sezione 12)."""

    def __init__(self, cfg: Config):
        import cv2
        self.cfg, self.cv2 = cfg, cv2
        self._feat = {}
        self.sift = cv2.SIFT_create(nfeatures=cfg.sift_features)

    def features(self, key):
        if key not in self._feat:
            cv2 = self.cv2
            g = cv2.imread(str(abs_of(key)), cv2.IMREAD_GRAYSCALE)
            if g is None:
                raise FileNotFoundError(key)
            s = self.cfg.sift_side / max(g.shape)
            if s < 1:
                g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            kp, desc = cv2.SIFT_create(nfeatures=self.cfg.sift_features).detectAndCompute(g, None)
            pts = np.float32([k.pt for k in kp]) if kp else np.zeros((0, 2), np.float32)
            self._feat[key] = (pts, desc)
        return self._feat[key]

    def verify(self, ka, kb) -> int:
        cv2 = self.cv2
        pa, da = self.features(ka)
        pb, db = self.features(kb)
        if da is None or db is None or len(da) < 2 or len(db) < 2:
            return 0
        bf = cv2.BFMatcher(cv2.NORM_L2)
        m = [a for a, b in (x for x in bf.knnMatch(da, db, k=2) if len(x) == 2)
             if a.distance < self.cfg.ratio * b.distance]
        if len(m) < self.cfg.min_matches:
            return 0
        A = np.float32([pa[x.queryIdx] for x in m])
        B = np.float32([pb[x.trainIdx] for x in m])
        H, mask = cv2.findHomography(A, B, cv2.RANSAC, self.cfg.ransac_px)
        return int(mask.sum()) if mask is not None else 0


_PAIRS = {}


def _shared_pairs(file: Path, sig: str) -> dict:
    if (file, sig) not in _PAIRS:
        d = json.loads(file.read_text()) if file.exists() else {}
        _PAIRS[(file, sig)] = d["pairs"] if d.get("sig") == sig else {}
    return _PAIRS[(file, sig)]


class InlierStore:
    """Inlier RANSAC. Cache a livello di coppia (query, riferimento) in results/advanced_demo/cache;
    le cache del notebook 02 (a livello di (query, locale)) si possono passare come `legacy`."""

    def __init__(self, cfg: Config, verifier: SiftVerifier, legacy_files=(), persist=True):
        self.cfg, self.ver, self.persist = cfg, verifier, persist
        self.file = CACHE_DIR / "inliers_pairs.json"
        self.sig = _sha1([cfg.sift_features, cfg.sift_side, cfg.ratio, cfg.min_matches, cfg.ransac_px])
        # persist=True: un solo dizionario su disco condiviso tra le istanze (valutazione offline);
        # persist=False: solo in memoria (video nuovi: niente risultati vecchi riusati per sbaglio)
        self.pairs = _shared_pairs(self.file, self.sig) if persist else {}
        self.legacy = {}
        for f in legacy_files:
            p = ROOT / f
            if p.exists():
                self.legacy.update(json.loads(p.read_text()))
        self._dirty = 0

    def pair(self, qk, rk) -> int:
        k = f"{qk}|{rk}"
        if k not in self.pairs:
            self.pairs[k] = self.ver.verify(qk, rk)
            self._dirty += 1
        return self.pairs[k]

    def poi(self, qk, poi, refs, use_legacy=True) -> int:
        if use_legacy and f"{qk}|{poi}" in self.legacy:
            return int(self.legacy[f"{qk}|{poi}"])
        return max(self.pair(qk, r) for r in refs) if refs else 0

    def prefetch(self, pairs):
        """Calcola in parallelo le coppie mancanti (OpenCV rilascia il GIL)."""
        todo = list(dict.fromkeys(p for p in pairs if f"{p[0]}|{p[1]}" not in self.pairs))
        if not todo:
            return 0
        keys = list(dict.fromkeys([k for p in todo for k in p]))
        with ThreadPoolExecutor(self.cfg.threads) as ex:
            list(ex.map(self.ver.features, keys))
            res = list(ex.map(lambda p: self.ver.verify(*p), todo))
        for (a, b), n in zip(todo, res):
            self.pairs[f"{a}|{b}"] = n
        self._dirty += len(todo)
        self.save()
        return len(todo)

    def save(self):
        if self._dirty and self.persist:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            self.file.write_text(json.dumps({"sig": self.sig, "pairs": self.pairs}))
            self._dirty = 0


# --------------------------------------------------------------------------------------------
# Database di riferimento
# --------------------------------------------------------------------------------------------
class ReferenceDB:
    """Foto di riferimento + frame dei video di giorno (sezione 10 del notebook 02)."""

    def __init__(self, cfg: Config, clip_store: EmbeddingStore, dino_store: EmbeddingStore):
        from baseline_ocr import load_pois
        from baseline_visual import list_images
        ref_dir, day_dir = abs_of(cfg.ref_dir), abs_of(cfg.day_dir)
        if not ref_dir.exists():
            raise FileNotFoundError(f"Cartella delle foto di riferimento mancante: {ref_dir}")
        ref = [(key_of(p), l) for p, l in list_images(ref_dir)]
        self.pois = sorted({l for _, l in ref})
        day = []
        if day_dir.exists():
            day = [(key_of(p), d.name) for d in sorted(day_dir.iterdir()) if d.is_dir() and d.name in self.pois
                   for p in sorted(d.glob("*.jpg"))]
        else:
            print(f"[db] {day_dir} non trovata: database con le sole foto")
        self.keys = [k for k, _ in ref] + [k for k, _ in day]
        self.y = np.array([l for _, l in ref] + [l for _, l in day])
        self.is_photo = np.array([True] * len(ref) + [False] * len(day))
        self.video = np.array([video_of(k) or "" for k in self.keys])
        self.C = clip_store.get(self.keys)
        self.D = dino_store.get(self.keys)
        self.names = load_names(cfg)
        self.kw, self.idf = load_pois(str(abs_of(cfg.names_csv)), set(self.pois))
        self.cfg = cfg

    def fingerprint(self) -> str:
        return _sha1(list(zip(self.keys, self.y.tolist())))

    def name(self, poi) -> str:
        return UNKNOWN_NAME if poi == UNKNOWN else self.names.get(poi, poi)

    def view(self, photos_only=False, exclude_video=None, exclude_poi=None) -> "DBView":
        m = np.ones(len(self.keys), bool)
        if photos_only:
            m &= self.is_photo
        if exclude_video:
            m &= self.video != exclude_video          # niente frame dello stesso video (leakage)
        if exclude_poi:
            m &= self.y != exclude_poi                # pseudo-sconosciuto: locale tolto dal database
        return DBView(self, m, exclude_poi)


def ocr_vocabulary(db: ReferenceDB, exclude_poi=None):
    from baseline_ocr import load_pois
    if not exclude_poi:
        return db.kw, db.idf
    return load_pois(str(abs_of(db.cfg.names_csv)), set(db.pois) - {exclude_poi})


class DBView:
    """Sottoinsieme del database con le matrici "centered" precalcolate (sim_centered del notebook 02)."""

    def __init__(self, db: ReferenceDB, mask, exclude_poi=None):
        self.db, self.mask = db, mask
        self.keys = [k for k, m in zip(db.keys, mask) if m]
        self.y = db.y[mask]
        C, D = db.C[mask], db.D[mask]
        self.mu_c, self.mu_d = C.mean(0, keepdim=True), D.mean(0, keepdim=True)
        self.Cn = self._norm(C, self.mu_c)
        self.Dn = self._norm(D, self.mu_d)
        self.idx = {p: np.where(self.y == p)[0] for p in db.pois}
        self.kw, self.idf = ocr_vocabulary(db, exclude_poi)

    @staticmethod
    def _norm(X, mu):
        Z = X - mu
        return Z / Z.norm(dim=-1, keepdim=True)

    def per_poi(self, s):
        # punteggio del locale = massimo sulle sue immagini; -1 se il locale non è nel database
        return np.stack([s[:, ix].max(1) if len(ix) else np.full(len(s), -1.0) for ix in self.idx.values()], 1)

    def sims(self, qc, qd):
        sc = (self._norm(qc, self.mu_c) @ self.Cn.T).numpy()
        sd = (self._norm(qd, self.mu_d) @ self.Dn.T).numpy()
        return sc, sd

    def refs_for(self, sd_row, c: int, m: int):
        """I m riferimenti del locale c più simili alla query secondo DINOv2 (come nel notebook 02)."""
        ix = self.idx[self.db.pois[c]]
        return [self.keys[j] for j in ix[np.argsort(-sd_row[ix])[:m]]]


# --------------------------------------------------------------------------------------------
# Scoring di un'immagine: CLIP, DINOv2, OCR, candidati, inlier, feature della fusione
# --------------------------------------------------------------------------------------------
FUSION_FEATURES = {"clip": ["clip_gap", "clip_margine"], "dino": ["dino_gap", "dino_margine"],
                   "common": ["log_inlier", "ocr", "ocr_gap", "ocr_letto"]}
VARIANTS = {"solo CLIP": ("clip",), "solo DINOv2": ("dino",), "CLIP + DINOv2": ("clip", "dino")}


def fusion_feature_names(use) -> list:
    return [n for m in ("clip", "dino") if m in use for n in FUSION_FEATURES[m]] + FUSION_FEATURES["common"]


def ocr_vector(ocr, kw, idf, pois, min_sim) -> np.ndarray:
    from baseline_ocr import score
    s = score(ocr, kw, idf, min_sim)
    return np.array([s.get(p, 0.0) for p in pois])


@dataclass
class ImageScores:
    key: str
    sc: np.ndarray                      # CLIP centered, un valore per locale
    sd: np.ndarray                      # DINOv2 centered
    t: np.ndarray                       # OCR (0 = nessuna parola chiave letta)
    cands: list                         # indici dei locali candidati
    inl: dict                           # candidato -> inlier RANSAC
    ocr: list = field(default_factory=list)


def candidate_set(sc, sd, t, k) -> list:
    cand = set(np.argsort(-sc)[:k]) | set(np.argsort(-sd)[:k])
    if t.max() > 0:
        cand.add(int(t.argmax()))
    return sorted(int(c) for c in cand)


def score_images(keys, view: DBView, clip_store, dino_store, ocr_lists, inl_store: InlierStore,
                 use_legacy=True) -> list:
    """Scoring di un gruppo di immagini contro una vista del database (stesso codice per test e video)."""
    cfg = view.db.cfg
    sc_all, sd_all = view.sims(clip_store.get(keys), dino_store.get(keys))
    Sc, Sd = view.per_poi(sc_all), view.per_poi(sd_all)
    T = np.array([ocr_vector(o, view.kw, view.idf, view.db.pois, cfg.ocr_min_sim) for o in ocr_lists])
    out, need = [], []
    for i, k in enumerate(keys):
        cands = candidate_set(Sc[i], Sd[i], T[i], cfg.top_k)
        if cfg.max_ransac_candidates:
            order = np.argsort(-(Sc[i] + Sd[i]))
            keep = [int(c) for c in order if c in cands][:cfg.max_ransac_candidates]
            if T[i].max() > 0 and int(T[i].argmax()) not in keep:
                keep.append(int(T[i].argmax()))
            cands = sorted(keep)
        refs = {c: view.refs_for(sd_all[i], c, cfg.m_ref) for c in cands}
        out.append((k, Sc[i], Sd[i], T[i], cands, refs, ocr_lists[i]))
        for c in cands:
            if not (use_legacy and f"{k}|{view.db.pois[c]}" in inl_store.legacy):
                need += [(k, r) for r in refs[c]]
    inl_store.prefetch(need)
    res = []
    for k, sc, sd, t, cands, refs, o in out:
        inl = {c: inl_store.poi(k, view.db.pois[c], refs[c], use_legacy) for c in cands}
        res.append(ImageScores(k, sc, sd, t, cands, inl, o))
    return res


def fusion_rows(s: ImageScores, use) -> np.ndarray:
    """Feature della sezione 14 del notebook 02, una riga per candidato."""
    X = []
    for k in s.cands:
        f = []
        if "clip" in use:
            o = np.sort(s.sc)[::-1]
            f += [s.sc[k] - o[0], o[0] - o[1]]
        if "dino" in use:
            o = np.sort(s.sd)[::-1]
            f += [s.sd[k] - o[0], o[0] - o[1]]
        t = s.t
        f += [np.log1p(s.inl[k]), t[k], t[k] - t.max(), float(t.max() > 0)]
        X.append(f)
    return np.array(X)


# --------------------------------------------------------------------------------------------
# Modelli: fusione adattiva e open-set, con manifest e controlli di compatibilità
# --------------------------------------------------------------------------------------------
def new_classifier(balanced=False):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000,
                                                              class_weight="balanced" if balanced else None))


class FusionModel:
    def __init__(self, pipe, use, pois):
        self.pipe, self.use, self.pois = pipe, tuple(use), list(pois)
        self.feature_names = fusion_feature_names(use)

    def prob_vector(self, s: ImageScores):
        """Probabilità 'questo candidato è giusto' per ogni locale (0 per i non candidati)."""
        p = np.zeros(len(self.pois))
        if s.cands:
            p[s.cands] = self.pipe.predict_proba(fusion_rows(s, self.use))[:, 1]
        return p


OPENSET_FEATURES = ["p_top", "p_margine", "clip_sim", "dino_sim", "clip_accordo", "dino_accordo",
                    "ocr_letto", "ocr_accordo", "log_inlier_scelto", "stabilita"]


def openset_vector(s: ImageScores, Pn_s, Pr_s, choice, hist) -> np.ndarray:
    o = np.sort(Pn_s)[::-1]
    return np.array([
        Pr_s[choice],                                        # probabilità (non normalizzata) del fusore
        o[0] - o[1],                                         # margine tra primo e secondo locale
        s.sc[choice], s.sd[choice],                          # similarità visive del locale scelto
        float(s.sc.argmax() == choice), float(s.sd.argmax() == choice),
        float(s.t.max() > 0), float(s.t.max() > 0 and s.t.argmax() == choice),
        np.log1p(s.inl.get(choice, 0)),
        np.mean(np.array(hist) == choice),                   # stabilità: scelte recenti uguali
    ])


class OpenSetModel:
    def __init__(self, pipe, threshold, features=OPENSET_FEATURES):
        self.pipe, self.threshold, self.features = pipe, float(threshold), list(features)

    def p_known(self, X) -> np.ndarray:
        X = np.atleast_2d(X)
        return self.pipe.predict_proba(X)[:, 1]


class TemporalState:
    """Aggregazione temporale causale: media delle probabilità degli ultimi N fotogrammi (sezione 15)."""

    def __init__(self, n):
        self.n, self.Pn, self.Pr, self.choices = n, [], [], []

    def push(self, P_raw):
        Pn = P_raw / P_raw.sum() if P_raw.sum() > 0 else P_raw
        self.Pn = (self.Pn + [Pn])[-self.n:]
        self.Pr = (self.Pr + [P_raw])[-self.n:]
        self.choices = (self.choices + [int(Pn.argmax())])[-self.n:]
        Pn_s, Pr_s = np.mean(self.Pn, 0), np.mean(self.Pr, 0)
        return Pn_s, Pr_s, int(Pn_s.argmax())


def save_models(fusion: FusionModel, openset: OpenSetModel | None, db: ReferenceDB, cfg: Config, info: dict,
                model_dir=MODEL_DIR):
    import joblib
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipe": fusion.pipe, "use": fusion.use, "pois": fusion.pois}, model_dir / "fusion.joblib")
    if openset is not None:
        joblib.dump({"pipe": openset.pipe, "threshold": openset.threshold, "features": openset.features},
                    model_dir / "openset.joblib")
    manifest = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "pois": db.pois,
        "fusion": {"variant": list(fusion.use), "features": fusion.feature_names,
                   "scaler": "StandardScaler (dentro la pipeline)"},
        "openset": None if openset is None else {"features": openset.features, "threshold": openset.threshold},
        "database": {"ref_dir": cfg.ref_dir, "day_dir": cfg.day_dir, "n_images": len(db.keys),
                     "fingerprint": db.fingerprint()},
        "models": cfg.model_signature(),
        "params": {k: v for k, v in asdict(cfg).items() if k in
                   ("top_k", "m_ref", "sift_features", "sift_side", "ratio", "min_matches", "ransac_px",
                    "n_temporal", "ocr_min_sim", "frame_side", "jpeg_quality")},
        "versions": library_versions(),
        "training": info,
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str))
    return manifest


def load_models(db: ReferenceDB, cfg: Config, model_dir=MODEL_DIR):
    """Carica fusione + open-set e verifica la compatibilità. Restituisce (fusion, openset, manifest, problemi)."""
    import joblib
    problems = []
    mf = model_dir / "manifest.json"
    if not (mf.exists() and (model_dir / "fusion.joblib").exists()):
        return None, None, None, ["modelli non salvati"]
    manifest = json.loads(mf.read_text())
    if manifest["pois"] != db.pois:
        problems.append("ordine/insieme dei locali diverso dal database attuale")
    if manifest["database"]["fingerprint"] != db.fingerprint():
        problems.append("database di riferimento cambiato (file o etichette diverse)")
    if manifest["models"] != cfg.model_signature():
        problems.append("modelli CLIP/DINOv2/OCR diversi")
    f = joblib.load(model_dir / "fusion.joblib")
    fusion = FusionModel(f["pipe"], f["use"], f["pois"])
    if fusion.feature_names != manifest["fusion"]["features"]:
        problems.append("ordine delle feature della fusione diverso")
    if fusion.pipe[-1].n_features_in_ != len(fusion.feature_names):
        problems.append("numero di feature del modello diverso")
    openset = None
    if (model_dir / "openset.joblib").exists():
        o = joblib.load(model_dir / "openset.joblib")
        openset = OpenSetModel(o["pipe"], o["threshold"], o["features"])
        if openset.features != OPENSET_FEATURES:
            problems.append("feature open-set diverse da quelle del codice")
    else:
        problems.append("modello open-set mancante")
    saved = manifest.get("versions", {}).get("sklearn")
    now = library_versions().get("sklearn")
    if saved != now:
        print(f"[modelli] attenzione: salvati con scikit-learn {saved}, ora {now}")
    return fusion, openset, manifest, problems


# --------------------------------------------------------------------------------------------
# Motore completo
# --------------------------------------------------------------------------------------------
TIMER_KEYS = ["decodifica + resize", "CLIP", "DINOv2", "OCR", "retrieval + OCR score", "SIFT + RANSAC",
              "fusione", "temporale + open-set"]


@dataclass
class VideoAnalysis:
    video: str
    frames: pd.DataFrame
    timings: pd.DataFrame
    summary: dict
    segments: pd.DataFrame
    boxes: dict                         # indice fotogramma -> [(poi, conf, box)] dall'OCR
    meta: dict

    def save(self, out_dir: Path):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.frames.to_csv(out_dir / "frames.csv", index=False)
        self.timings.to_csv(out_dir / "timings.csv", index=False)
        self.segments.to_csv(out_dir / "segments.csv", index=False)
        (out_dir / "summary.json").write_text(json.dumps({"summary": self.summary, "meta": self.meta},
                                                         indent=2, ensure_ascii=False, default=str))


class GeoVisionEngine:
    def __init__(self, cfg: Config | None = None, verbose=True):
        self.cfg = cfg or Config()
        self.verbose = verbose
        self.enc = Encoders(self.cfg)
        self.clip_store = EmbeddingStore("clip", self.cfg, self.enc)
        self.dino_store = EmbeddingStore("dino", self.cfg, self.enc)
        self.ocr_store = OCRStore(self.cfg, self.enc)
        self.verifier = SiftVerifier(self.cfg)
        self.inl_live = None                                      # creato per ogni video (solo in memoria)
        self.db = ReferenceDB(self.cfg, self.clip_store, self.dino_store)
        self.fusion = self.openset = self.manifest = None

    def log(self, *a):
        if self.verbose:
            print(*a)

    # ---- modelli --------------------------------------------------------------------------
    def load_or_build(self, rebuild=False):
        problems = ["ricostruzione richiesta"] if rebuild else None
        if not rebuild:
            self.fusion, self.openset, self.manifest, problems = load_models(self.db, self.cfg)
        if problems:
            self.log("Modelli da (ri)costruire:", "; ".join(problems))
            from geovision_experiments import build_and_save
            build_and_save(self)
            self.fusion, self.openset, self.manifest, problems = load_models(self.db, self.cfg)
            if problems:
                raise RuntimeError("Modelli ancora incompatibili dopo la ricostruzione: " + "; ".join(problems))
        self.log(f"Modelli pronti: fusione {self.fusion.use}, open-set soglia {self.openset.threshold:.3f}")
        return self

    # ---- un fotogramma ---------------------------------------------------------------------
    def warmup(self, keys=None):
        """Precalcola i punti SIFT del database (una tantum): poi ogni fotogramma paga solo il matching."""
        keys = keys or self.db.keys
        t0 = time.perf_counter()
        with ThreadPoolExecutor(self.cfg.threads) as ex:
            list(ex.map(self.verifier.features, keys))
        return time.perf_counter() - t0

    def score_frame(self, key, view: DBView, ocr, timer) -> ImageScores:
        from PIL import Image
        img = Image.open(abs_of(key)).convert("RGB")
        t0 = time.perf_counter()
        qc = self.enc.embed_clip([img]); t1 = time.perf_counter()     # calcolati sempre: niente cache
        qd = self.enc.embed_dino([img]); t2 = time.perf_counter()
        sc_all, sd_all = view.sims(qc, qd)
        Sc, Sd = view.per_poi(sc_all)[0], view.per_poi(sd_all)[0]
        T = ocr_vector(ocr, view.kw, view.idf, self.db.pois, self.cfg.ocr_min_sim)
        cands = candidate_set(Sc, Sd, T, self.cfg.top_k)
        if self.cfg.max_ransac_candidates:
            order = [int(c) for c in np.argsort(-(Sc + Sd)) if c in cands][:self.cfg.max_ransac_candidates]
            if T.max() > 0 and int(T.argmax()) not in order:
                order.append(int(T.argmax()))
            cands = sorted(order)
        t3 = time.perf_counter()
        inl = {c: self.inl_live.poi(key, self.db.pois[c], view.refs_for(sd_all[0], c, self.cfg.m_ref), False)
               for c in cands}
        self.verifier._feat.pop(key, None)                 # i punti della query non servono più
        t4 = time.perf_counter()
        timer["CLIP"] += t1 - t0; timer["DINOv2"] += t2 - t1
        timer["retrieval + OCR score"] += t3 - t2; timer["SIFT + RANSAC"] += t4 - t3
        return ImageScores(key, Sc, Sd, T, cands, inl, ocr)

    def clues(self, s: ImageScores, choice) -> dict:
        from baseline_ocr import normalize
        pois = self.db.pois
        words = sorted({w for txt, c in s.ocr for w in normalize(txt)})
        kws = self.db.kw.get(pois[choice], set()) if choice is not None else set()
        from rapidfuzz import fuzz
        hit = sorted({w for w in words for k in kws if fuzz.ratio(k, w) / 100 >= self.cfg.ocr_min_sim})
        return {"clip_top": pois[int(s.sc.argmax())], "dino_top": pois[int(s.sd.argmax())],
                "ocr_top": pois[int(s.t.argmax())] if s.t.max() > 0 else "",
                "ocr_parole": " ".join(words[:12]), "ocr_match": " ".join(hit),
                "inlier_scelto": int(s.inl.get(choice, 0))}

    def localize_text(self, key, ocr_res, view: DBView):
        """Localizzazione spaziale (multi-locale): solo box di testo leggibili e attribuiti in modo univoco."""
        from baseline_ocr import score
        out = []
        for txt, conf, box in ocr_res:
            if conf < self.cfg.loc_min_conf:
                continue
            s = score([(txt, conf)], view.kw, view.idf, self.cfg.ocr_min_sim)
            vals = sorted(s.values(), reverse=True)
            if vals and vals[0] > 0 and (len(vals) == 1 or vals[0] > vals[1]):
                poi = max(s, key=s.get)
                xs, ys = [p[0] for p in box], [p[1] for p in box]
                out.append({"poi": poi, "testo": txt, "conf": round(conf, 3),
                            "box": [min(xs), min(ys), max(xs), max(ys)]})
        return out

    # ---- video ---------------------------------------------------------------------------
    def analyze_video(self, video, every=None, ocr_every=None, max_seconds=None, progress=True,
                      exclude_same_video=True) -> VideoAnalysis:
        """Analizza un video file. Nessun ground truth: solo il video e il database."""
        import cv2
        if self.fusion is None:
            self.load_or_build()
        every = every or self.cfg.every
        video = Path(video)
        if not video.exists():
            raise FileNotFoundError(f"Video non trovato: {video}")
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV non riesce ad aprire {video} (file danneggiato o codec non supportato)")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, round(fps * every))                 # stessa regola di prepare_rome.extract
        stem = video.stem
        # leakage: se il video è già nel database (frame di giorno), i suoi frame vengono esclusi
        in_db = stem in set(self.db.video)
        sess = LiveSession(self, stem, ocr_every or self.cfg.ocr_every,
                           exclude_video=stem if (exclude_same_video and in_db) else None)
        idx = 0
        t_start = time.perf_counter()
        while True:
            t0 = time.perf_counter()
            if not cap.grab():
                break
            if idx % step:                                     # fotogramma saltato: solo decodifica
                sess.timer["decodifica + resize"] += time.perf_counter() - t0
                idx += 1
                continue
            ok, frame = cap.retrieve()
            if not ok:
                break
            t_sec = idx / fps
            if max_seconds and t_sec > max_seconds:
                break
            sess.timer["decodifica + resize"] += time.perf_counter() - t0
            sess.process(frame, t_sec)
            idx += 1
            if progress and len(sess.rows) % 10 == 0:
                print(f"  {len(sess.rows)} fotogrammi analizzati (t = {t_sec:.1f} s)")
        cap.release()
        total = time.perf_counter() - t_start
        if not sess.rows:
            raise RuntimeError(f"Nessun fotogramma letto da {video}")
        duration = n_total / fps if n_total else sess.rows[-1]["t"] + every
        if max_seconds:
            duration = min(duration, max_seconds)              # tempo reale: solo il tratto analizzato
        res = sess.result(str(video), total, duration, every)
        res.meta.update({"fps_video": fps, "step": step, "video_nel_database": in_db})
        return res

    def summarize(self, frames: pd.DataFrame) -> dict:
        acc = frames[frames["accettato"]]
        frac = len(acc) / len(frames)
        if len(acc) == 0 or frac < 0.5:
            best, conf = UNKNOWN, 1 - frac
        else:
            votes = acc.groupby("pred_finale")["conf_liscia"].sum()
            best = votes.idxmax()
            conf = float(votes.max() / frames["conf_liscia"].sum())
        # candidato più votato dalla predizione lisciata (utile quando la risposta è "sconosciuto")
        cand = best if best != UNKNOWN else frames["pred_liscia"].value_counts().idxmax()
        sub = frames[frames["pred_liscia"] == cand]
        return {"predizione": best, "nome": self.db.name(best), "confidenza": round(conf, 3),
                "candidato_piu_vicino": cand, "nome_candidato": self.db.name(cand),
                "frazione_fotogrammi_accettati": round(frac, 3),
                "p_known_medio": round(float(frames["p_known"].mean()), 3),
                "indizi (sul candidato)": {"ocr_parole_lette": " ".join(sorted({w for s in sub["ocr_match"] for w in s.split()})),
                           "accordo_clip": round(float((sub["clip_top"] == cand).mean()), 3) if len(sub) else 0.0,
                           "accordo_dino": round(float((sub["dino_top"] == cand).mean()), 3) if len(sub) else 0.0,
                           "inlier_mediani": float(sub["inlier_scelto"].median()) if len(sub) else 0.0}}

    def segments(self, frames: pd.DataFrame, min_len=2) -> pd.DataFrame:
        """Tratti consecutivi con la stessa predizione finale (utile nei video con più locali)."""
        seg, cur = [], None
        for r in frames.itertuples():
            if cur and cur["poi"] == r.pred_finale:
                cur["fine"] = r.t; cur["n"] += 1; cur["conf"].append(r.conf_liscia)
            else:
                if cur:
                    seg.append(cur)
                cur = {"poi": r.pred_finale, "inizio": r.t, "fine": r.t, "n": 1, "conf": [r.conf_liscia]}
        seg.append(cur)
        out = pd.DataFrame([{"locale": s["poi"], "nome": self.db.name(s["poi"]), "inizio_s": s["inizio"],
                             "fine_s": s["fine"], "fotogrammi": s["n"], "conf_media": round(np.mean(s["conf"]), 3)}
                            for s in seg if s["n"] >= min_len])
        return out


class LiveSession:
    """Analisi in corso (video o webcam): un fotogramma alla volta, usando solo passato e presente."""

    def __init__(self, engine: GeoVisionEngine, name: str, ocr_every=1, exclude_video=None):
        cfg = engine.cfg
        self.eng, self.name = engine, name
        self.view = engine.db.view(exclude_video=exclude_video)
        self.ocr_every = max(1, int(ocr_every))
        self.state = TemporalState(cfg.n_temporal)
        engine.inl_live = InlierStore(cfg, engine.verifier, persist=False)
        self.timer = {k: 0.0 for k in TIMER_KEYS}
        self.rows, self.boxes = [], {}
        self.last_ocr, self.last_res = [], []
        self.frame_dir = OUT_DIR / "frames" / name
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        self.frame_w = None

    def process(self, frame_bgr, t_sec: float) -> dict:
        import cv2
        eng, cfg = self.eng, self.eng.cfg
        pois = eng.db.pois
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        s = cfg.frame_side / max(h, w)                     # 1280 px sul lato lungo, JPEG q90: come i dati
        frame = cv2.resize(frame_bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        self.frame_w = frame.shape[1]
        key = key_of(self.frame_dir / f"{self.name}_t{t_sec:06.2f}s.jpg")
        cv2.imwrite(str(abs_of(key)), frame, [cv2.IMWRITE_JPEG_QUALITY, cfg.jpeg_quality])
        self.timer["decodifica + resize"] += time.perf_counter() - t0

        n = len(self.rows)
        t0 = time.perf_counter()
        fresh = n % self.ocr_every == 0
        if fresh:
            self.last_res = eng.enc.read_text(abs_of(key))
            self.last_ocr = [(t, c) for t, c, _ in self.last_res]
        self.timer["OCR"] += time.perf_counter() - t0

        sco = eng.score_frame(key, self.view, self.last_ocr, self.timer)

        t0 = time.perf_counter()
        P_raw = eng.fusion.prob_vector(sco)
        f_choice = int(P_raw.argmax())
        self.timer["fusione"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        Pn_s, Pr_s, choice = self.state.push(P_raw)
        xo = openset_vector(sco, Pn_s, Pr_s, choice, self.state.choices)
        pk = float(eng.openset.p_known(xo)[0])
        accepted = pk >= eng.openset.threshold
        self.timer["temporale + open-set"] += time.perf_counter() - t0

        final = pois[choice] if accepted else UNKNOWN
        row = {"i": n, "t": round(t_sec, 2), "frame": key,
               "pred_frame": pois[f_choice], "conf_frame": round(float(P_raw[f_choice] / max(P_raw.sum(), 1e-9)), 3),
               "p_frame_raw": round(float(P_raw[f_choice]), 3),
               "pred_liscia": pois[choice], "conf_liscia": round(float(Pn_s[choice]), 3),
               "p_known": round(pk, 3), "accettato": accepted, "pred_finale": final,
               "nome_finale": eng.db.name(final), "ocr_nuovo": fresh, "n_candidati": len(sco.cands),
               **eng.clues(sco, choice)}
        row.update({f"os_{k}": round(float(v), 4) for k, v in zip(OPENSET_FEATURES, xo)})
        self.rows.append(row)
        self.boxes[n] = eng.localize_text(key, self.last_res, self.view) if fresh else self.boxes.get(n - 1, [])
        return row

    def result(self, source: str, total: float, duration: float, every: float) -> VideoAnalysis:
        eng = self.eng
        frames = pd.DataFrame(self.rows)
        timings = pd.DataFrame([{"modulo": k, "secondi totali": round(v, 3),
                                 "ms per fotogramma": round(1000 * v / len(frames), 1)}
                                for k, v in self.timer.items()])
        timings.loc[len(timings)] = {"modulo": "TOTALE (misurato)", "secondi totali": round(total, 3),
                                     "ms per fotogramma": round(1000 * total / len(frames), 1)}
        summary = eng.summarize(frames)
        summary.update({"durata_video_s": round(duration, 2), "fotogrammi_analizzati": len(frames),
                        "tempo_elaborazione_s": round(total, 2),
                        "fps_elaborazione": round(len(frames) / total, 2),
                        "fattore_tempo_reale": round(duration / total, 3),
                        "fps_richiesti_tempo_reale": round(1 / every, 2)})
        meta = {"frame_w": self.frame_w, "soglia": eng.openset.threshold, "n_temporal": eng.cfg.n_temporal,
                "every": every, "ocr_every": self.ocr_every, "device": eng.enc.device,
                "frame_esclusi_dal_db": int((~self.view.mask).sum()),
                "modelli": eng.manifest.get("created") if eng.manifest else None}
        return VideoAnalysis(source, frames, timings, summary, eng.segments(frames), self.boxes, meta)
