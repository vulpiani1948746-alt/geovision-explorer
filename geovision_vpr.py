"""Descrittori globali di modelli VPR pre-addestrati (BoQ, SALAD) per il confronto con TextInPlace.

Modelli ufficiali degli autori, addestrati su GSV-Cities (strade all'aperto), usati così come sono:
  boq_r50     BoQ + ResNet-50, 16384 dimensioni, 384x384   (il ramo visivo usato da TextInPlace, senza il loro
              riaddestramento al chiuso)
  boq_dino    BoQ + DINOv2 ViT-B/14, 12288 dimensioni, 322x322
  salad       SALAD + DINOv2 ViT-B/14, 8448 dimensioni, 322x322
Codice e pesi stanno fuori dal progetto (VPR_DIR); le reti vengono costruite senza pesi di partenza e riempite
con i file ufficiali (torch.load con weights_only=True). Preprocessing come nei README degli autori.
Cache: results/textinplace/emb_<modello>.npz
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
VPR_DIR = Path.home() / "Downloads/geovision-vpr-modelli"
OUT = ROOT / "results/textinplace"
MODELS = {"boq_r50": ("BoQ ResNet-50", 384), "boq_dino": ("BoQ DINOv2", 322), "salad": ("SALAD DINOv2", 322)}


_HUB_LOAD = None


def _dinov2():
    return _HUB_LOAD(str(VPR_DIR / "code/dinov2"), "dinov2_vitb14", source="local", pretrained=False)


def build(name):
    import torch
    global _HUB_LOAD
    _HUB_LOAD = _HUB_LOAD or torch.hub.load
    code = VPR_DIR / "code"
    if name.startswith("boq"):
        sys.path.insert(0, str(code / "Bag-of-Queries/src"))
        import backbones
        from boq import BoQ
        if name == "boq_r50":
            bb = backbones.ResNet("resnet50", pretrained=False, unfreeze_n_blocks=0, crop_last_block=True)
            agg = BoQ(in_channels=bb.out_channels, proj_channels=512, num_queries=64, num_layers=2, row_dim=32)
            file = "resnet50_16384.pth"
        else:
            hub = torch.hub.load
            torch.hub.load = lambda *a, **k: _dinov2()          # stessa architettura, senza scaricare pesi
            try:
                bb = backbones.DinoV2()
            finally:
                torch.hub.load = hub
            agg = BoQ(in_channels=bb.out_channels, proj_channels=384, num_queries=64, num_layers=2, row_dim=32)
            file = "dinov2_12288.pth"
    else:
        sys.path.insert(0, str(code / "salad"))
        from models.aggregators.salad import SALAD
        from models.backbones.dinov2 import DINOv2
        hub = torch.hub.load
        torch.hub.load = lambda *a, **k: _dinov2()
        try:
            bb = DINOv2("dinov2_vitb14", num_trainable_blocks=4, norm_layer=True, return_token=True)
        finally:
            torch.hub.load = hub
        agg = SALAD(num_channels=768, num_clusters=64, cluster_dim=128, token_dim=256)
        file = "dino_salad.ckpt"

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone, self.aggregator = bb, agg

        def forward(self, x):
            y = self.aggregator(self.backbone(x))
            return y[0] if isinstance(y, tuple) else y           # BoQ restituisce anche l'attenzione

    m = Model()
    sd = torch.load(VPR_DIR / "weights" / file, map_location="cpu", weights_only=True)
    sd = sd.get("state_dict", sd)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    assert not missing and not unexpected, (name, missing[:5], unexpected[:5])
    return m.eval()


def transform(name):
    import torchvision.transforms as T
    side = MODELS[name][1]
    interp = T.InterpolationMode.BILINEAR if name == "salad" else T.InterpolationMode.BICUBIC
    return T.Compose([T.ToTensor(), T.Resize((side, side), interpolation=interp, antialias=True),
                      T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])


def descriptors(name, keys) -> dict:
    """{chiave immagine: descrittore L2-normalizzato}; calcola solo quelli mancanti dalla cache."""
    import torch
    from PIL import Image
    from geovision_engine import abs_of
    f = OUT / f"emb_{name}.npz"
    have = {}
    if f.exists():
        z = np.load(f, allow_pickle=False)
        have = dict(zip(z["keys"].tolist(), z["E"]))
    todo = [k for k in dict.fromkeys(keys) if k not in have]
    if todo:
        dev = "mps" if torch.backends.mps.is_available() else "cpu"
        m, tf = build(name).to(dev), transform(name)
        with torch.no_grad():
            for i in range(0, len(todo), 16):
                part = todo[i:i + 16]
                x = torch.stack([tf(Image.open(abs_of(k)).convert("RGB")) for k in part]).to(dev)
                e = torch.nn.functional.normalize(m(x).float(), dim=-1).cpu().numpy()
                have.update(zip(part, e))
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez(f, keys=np.array(list(have)), E=np.stack(list(have.values())))
    return {k: have[k] for k in keys}
