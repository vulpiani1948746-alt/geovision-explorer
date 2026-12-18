"""Privacy per la demo: trova volti, teste di persone e targhe, da sfocare. Le insegne si lasciano leggibili.

Modelli già addestrati, usati così come sono (niente addestramento nostro):
  - YuNet (OpenCV Zoo, MIT)               -> volti, con cv2.FaceDetectorYN
  - Faster R-CNN ResNet-50 FPN v2 (COCO, torchvision, BSD) -> persone e veicoli
Le targhe si cercano con OpenCV SOLO dentro i veicoli (rettangolo chiaro, largo circa 4-5 volte l'altezza):
così un'insegna sopra un negozio non può essere scambiata per una targa.

I pesi stanno in ~/Downloads/geovision-privacy-modelli (fuori dal repository).
Serve solo al disegno della demo: non cambia nessun risultato del sistema.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path.home() / "Downloads/geovision-privacy-modelli"
YUNET = WEIGHTS / "face_detection_yunet_2023mar.onnx"
FRCNN = WEIGHTS / "fasterrcnn_resnet50_fpn_v2_coco-dd69338a.pth"
PERSON, VEHICLES = 1, {3, 4, 6, 8}          # COCO: persona; auto, moto, autobus, camion


def _iou_cover(a, b):
    """Quota del riquadro a coperta da b."""
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


class Privacy:
    def __init__(self, person_thr=0.4, vehicle_thr=0.7, face_thr=0.6):
        import torch
        import torchvision
        self.torch = torch
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        m = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None, weights_backbone=None, box_score_thresh=0.3)
        m.load_state_dict(torch.load(FRCNN, map_location="cpu", weights_only=True))
        self.det = m.eval().to(self.dev)
        self.face = cv2.FaceDetectorYN.create(str(YUNET), "", (320, 320), face_thr, 0.3, 5000)
        self.pt, self.vt = person_thr, vehicle_thr

    # ---- rilevatori ----
    def objects(self, bgr):
        x = self.torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).to(self.dev)
        with self.torch.no_grad():
            o = self.det([x])[0]
        b, l, s = o["boxes"].cpu().numpy(), o["labels"].cpu().numpy(), o["scores"].cpu().numpy()
        people = [tuple(bb) for bb, ll, ss in zip(b, l, s) if ll == PERSON and ss >= self.pt]
        cars = [tuple(bb) for bb, ll, ss in zip(b, l, s) if ll in VEHICLES and ss >= self.vt]
        return people, cars

    def faces(self, bgr, scale=1.5):
        """YuNet su un'immagine ingrandita, per i volti piccoli e lontani."""
        h, w = bgr.shape[:2]
        big = cv2.resize(bgr, (int(w * scale), int(h * scale)))
        self.face.setInputSize((big.shape[1], big.shape[0]))
        _, f = self.face.detect(big)
        if f is None:
            return []
        return [(x / scale, y / scale, (x + fw) / scale, (y + fh) / scale, sc) for x, y, fw, fh, *_, sc in f]

    @staticmethod
    def plates(bgr, car):
        """Rettangoli chiari tipo targa nella metà bassa del veicolo."""
        x1, y1, x2, y2 = map(int, car)
        cw, ch = x2 - x1, y2 - y1
        if cw < 50:
            return []
        y0 = y1 + int(0.4 * ch)
        roi = bgr[y0:y2, x1:x2]
        if roi.size == 0:
            return []
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        g = cv2.bilateralFilter(g, 7, 40, 40)
        th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, -8)
        th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))
        out = []
        for c in cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            x, y, w, h = cv2.boundingRect(c)
            if h < 6 or not (2.2 <= w / h <= 6.5) or not (0.08 * cw <= w <= 0.45 * cw):
                continue
            if cv2.contourArea(c) < 0.5 * w * h:
                continue
            out.append((x1 + x, y0 + y, x1 + x + w, y0 + y + h))
        return out

    # ---- tutto insieme ----
    def regions(self, bgr, signs=()):
        """Riquadri da sfocare, in pixel di bgr. signs = insegne lette dal sistema (da non toccare)."""
        people, cars = self.objects(bgr)
        out = []
        H = bgr.shape[0]
        for x1, y1, x2, y2 in people:                                   # testa: parte alta della persona
            h, w = y2 - y1, x2 - x1
            cx = (x1 + x2) / 2
            if y2 >= H - 3 and h < 2.6 * w:                             # tagliata dal bordo: si vedono solo testa e spalle
                hw = 0.4 * w
                out.append((cx - hw, y1 - 0.03 * h, cx + hw, y1 + 1.15 * w))
            else:
                top = 0.5 if h < 90 else 0.32
                hw = max(w * 0.42, h * 0.1)
                out.append((cx - hw, y1 - 0.02 * h, cx + hw, y1 + top * h))
        for x1, y1, x2, y2, sc in self.faces(bgr):                       # volti, anche fuori dalle persone trovate
            box = (x1, y1, x2, y2)
            in_person = any(_iou_cover(box, p) > 0.6 for p in people)
            on_sign = any(_iou_cover(box, s) > 0.3 for s in signs)
            if in_person or (sc >= 0.85 and not on_sign):              # un logo-volto su un'insegna non si sfoca
                out.append(box)
        for car in cars:
            for p in self.plates(bgr, car):
                if not any(_iou_cover(p, s) > 0.3 for s in signs):
                    out.append(p)
        return out


class Smoother:
    """Tiene i riquadri anche per qualche fotogramma dopo: se il rilevatore li perde per un attimo, non 'lampeggiano'."""
    def __init__(self, keep=4):
        self.keep, self.hist = keep, []

    def __call__(self, boxes):
        self.hist = (self.hist + [list(boxes)])[-self.keep:]
        return [b for frame in self.hist for b in frame]
