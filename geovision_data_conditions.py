"""Fase E - ci sono le condizioni per il metric learning? Conta i dati INDIPENDENTI della zona 1 (nessun addestramento).

  python geovision_data_conditions.py   -> results/fase_E/condizioni_metric_learning.csv
"""
import pandas as pd

import geovision_engine as ge
from geovision_experiments import list_set

OUT = ge.ROOT / "results" / "fase_E"
if __name__ == "__main__":
    rows = []
    for tag, folder in (("foto di riferimento", "data/rome_reference"), ("giorno", "data/rome_test"), ("sera", "data/rome_night_test")):
        for k, y in zip(*list_set(folder)):
            rows.append({"locale": y, "fonte": tag, "ripresa": ge.video_of(k) or k.split("/")[-1], "video": ge.video_of(k) is not None})
    d = pd.DataFrame(rows)
    day_v, night_v, photo = d[(d.fonte == "giorno")], d[(d.fonte == "sera") & d.video], d[d.fonte == "foto di riferimento"]
    t = pd.DataFrame({"foto di riferimento": photo.groupby("locale").size(), "fotogrammi di giorno": day_v.groupby("locale").size(),
                      "video di giorno": day_v.groupby("locale").ripresa.nunique(), "video di sera": night_v.groupby("locale").ripresa.nunique()}).fillna(0).astype(int)
    t["due video di giorno (train e validation separati)"] = t["video di giorno"] >= 2
    t["giorno e sera"] = (t["video di giorno"] >= 1) & (t["video di sera"] >= 1)
    OUT.mkdir(parents=True, exist_ok=True)
    t.reset_index().to_csv(OUT / "condizioni_metric_learning.csv", index=False)
    print(t.to_string(), "\n\nlocali:", len(t), "| video di giorno:", day_v.ripresa.nunique(), "| video di sera:", night_v.ripresa.nunique(),
          "| locali con almeno 2 video di giorno:", t.iloc[:, 4].sum(), "| locali con giorno e sera:", t.iloc[:, 5].sum())
    for dim, n in (("CLIP 512 -> 64", 512 * 64), ("CLIP+DINOv2 1280 -> 128", 1280 * 128)):
        print(f"parametri di una proiezione lineare {dim}: {n}")
