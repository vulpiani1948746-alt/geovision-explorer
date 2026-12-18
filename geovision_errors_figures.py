"""Grafici (senza immagini della strada) ed esempi (con fotogrammi: SOLO locali, mai su GitHub) delle fasi B, C, D.

  python geovision_errors_figures.py   -> results/analisi_errori/figure/*.png, results/analisi_errori/esempi/*.jpg
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

import geovision_engine as ge
import geovision_textinplace as gt
from geovision_errors_data import OUT, base

FIG, EX = OUT / "figure", OUT / "esempi"
BLUE, ORANGE, RED, GRAY, INK, SOFT = "#257de0", "#f47230", "#ec4647", "#c9c9c9", "#191919", "#666666"
plt.rcParams.update({"font.family": "Helvetica", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#d5d5d5",
                     "figure.dpi": 150, "axes.titlelocation": "left", "axes.titlesize": 12, "axes.titleweight": "bold"})


def save(fig, name):
    fig.tight_layout(); fig.savefig(FIG / name, bbox_inches="tight", facecolor="white"); plt.close(fig)


def hbars(ax, labels, values, colors, fmt="{:g}"):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=.55, color=colors)
    for i, v in zip(y, values):
        ax.text(v + max(values) * .015, i, fmt.format(v), va="center", color=INK)
    ax.set_yticks(y, labels); ax.tick_params(length=0); ax.set_xticks([]); ax.spines[["bottom"]].set_visible(False)


def charts():
    s = pd.read_csv(OUT / "sistema_stadi.csv").set_index("stadio").immagini
    order = [("ok: nome giusto", "Nome giusto detto"), ("8. scelta giusta, rifiutata dall'open-set", "Scelta giusta, ma rifiutata (open-set)"),
             ("fusione: candidato giusto non scelto", "Giusto tra i candidati, non scelto"),
             ("media temporale: peggiora", "Media temporale: passa a un altro locale"), ("1. locale giusto fuori dai candidati", "Giusto fuori dai candidati")]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    hbars(ax, [l for _, l in order], [int(s.get(k, 0)) for k, _ in order], [BLUE] + [GRAY] * 4)
    ax.set_title(f"Di sera la perdita più grande è la prudenza, non un nome sbagliato\n({s.sum()} immagini di locali noti; nomi sbagliati detti: 0)")
    save(fig, "1_sistema_sera.png")

    v = pd.read_csv(OUT / "controllo_visivo.csv").set_index("esito").immagini
    order = [("letta_male", "Nome inquadrato, lettere sbagliate"), ("illeggibile", "Nome illeggibile anche a occhio"), ("non_visibile", "Nome non inquadrato"),
             ("nome_generico", "Insegna senza nome proprio"), ("non_trovata", "Nome leggibile, nessun riquadro")]
    fig, ax = plt.subplots(figsize=(8, 2.9))
    hbars(ax, [l for _, l in order], [int(v[k]) for k, _ in order], [BLUE] + [GRAY] * 4)
    ax.set_title(f"Zona 1, sera: perché EasyOCR non dà il nome\n(controllo a occhio su {v.sum()} immagini, da ricontrollare)")
    save(fig, "2_perche_non_legge.png")

    r = pd.read_csv(OUT / "riordino.csv")
    names = {"B1 TextInPlace cifre": "TextInPlace, filtro cifre", "B2 TextInPlace senza filtro": "TextInPlace, senza filtro",
             "C1 parole approssimate": "Parole approssimate (C1)", "C2 parole contro nomi": "Parole contro nomi (C2)", "fusione": "Fusione adattiva"}
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, (ins, t, n) in zip(axs, [("giorno", "Giorno", 400), ("sera", "Sera", 299)]):
        x = r[r.insieme == ins].set_index("metodo").loc[list(names)]
        y = np.arange(len(x))[::-1]
        ax.barh(y, 100 * x["7. corregge"] / n, height=.55, color=BLUE, label="corregge il visivo")
        ax.barh(y, -100 * x["6. peggiora"] / n, height=.55, color=RED, label="rovina il visivo")
        for i, a, c in zip(y, x["7. corregge"], x["6. peggiora"]):
            ax.text(100 * a / n + .4, i, f"+{a}", va="center"); ax.text(-100 * c / n - .4, i, f"−{c}", va="center", ha="right")
        ax.axvline(0, color="#999999", lw=1); ax.set_xlim(-13, 18); ax.set_yticks(y, names.values()); ax.tick_params(length=0)
        ax.set_xlabel("% delle immagini"); ax.set_title(f"{t} ({n} immagini)"); ax.spines["left"].set_visible(False)
    axs[1].legend(frameon=False, loc="upper right", fontsize=9)
    save(fig, "3_riordino_corregge_rovina.png")

    f = ge.ROOT / "results/orb_sift/per_candidato.csv"
    if f.exists():
        d = pd.read_csv(f)
        fig, axs = plt.subplots(2, 2, figsize=(10, 4.6), sharex=True)
        from sklearn.metrics import roc_auc_score
        bins = np.linspace(0, np.log1p(1000), 28)
        for i, ins in enumerate(("giorno", "sera")):
            for j, m in enumerate(("SIFT", "ORB")):
                ax, x = axs[i, j], d[d.insieme == ins]; c = f"inlier {m} 0.75"
                for ok, col, l in ((False, ORANGE, "locale sbagliato"), (True, BLUE, "locale giusto")):
                    v = np.log1p(x[c][x.giusto == ok]); ax.hist(v, bins=bins, weights=np.full(len(v), 100 / len(v)), histtype="step", lw=2, color=col, label=l)
                ax.set_title(f"{m}, {ins}: AUC {roc_auc_score(x.giusto, x[c]):.2f}"); ax.set_ylim(0, 80)
                ax.set_xticks(np.log1p([0, 10, 30, 100, 300, 1000]), [0, 10, 30, 100, 300, 1000])
        for ax in axs[:, 0]: ax.set_ylabel("% dei candidati")
        for ax in axs[1]: ax.set_xlabel("inlier RANSAC (scala logaritmica)")
        axs[0, 1].legend(frameon=False, fontsize=9)
        save(fig, "4_orb_sift_inlier.png")


def examples():
    """Query | immagine del database che ha vinto. Contiene passanti: resta sul computer."""
    b, d = base(), pd.read_pickle(OUT / "cache/per_immagine.pkl").set_index("key")
    R, N = {r["key"]: r for r in b["rows"]}, b["names"]
    x = pd.read_csv(OUT / "sistema_per_immagine.csv").set_index("key")
    T = "data/rome_night_test/"
    best = lambda r, shop: max((k for k, y in zip(r["db_keys"], r["db_y"]) if y == shop), key=lambda k: r["vis"][r["db_keys"].index(k)])
    two = x[(x["posto visivo"].between(2, 5)) & (x["ok fusione"] == False) & (x.vero == "P18")].index[0]        # noqa: E712
    rej = x[x.stadio.str.startswith("8") & (x.vero == "P17")].index[5]
    ok = x[x.stadio.str.startswith("ok") & (x.vero == "P03")].index[10]
    cases = [("giusto", "Sistema giusto: nome accettato", ok, d.loc[ok, "A visivo"]),
             ("2", "Caso 2. Giusto tra i primi 5, non primo", two, d.loc[two, "A visivo"]),
             ("6", "Caso 6. Il testo rovina un visivo giusto", T + "P17/IMG_9106.jpg", d.loc[T + "P17/IMG_9106.jpg", "B2 TextInPlace senza filtro"]),
             ("7", "Caso 7. Il testo corregge un visivo sbagliato", T + "P19/IMG_9102_t014.03s.jpg", d.loc[T + "P19/IMG_9102_t014.03s.jpg", "C1 parole approssimate"]),
             ("8", "Caso 8. Scelta giusta, open-set rifiuta", rej, d.loc[rej, "fusione"])]
    for tag, title, k, won in cases:
        r = R[k]; ref = best(r, won)
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
        for a, p, c in ((ax[0], k, f"{title}\nvero: {N[r['vero']]}  |  letto: {' '.join(sorted(r['q'][0]))[:60] or '(niente)'}"),
                        (ax[1], ref, f"ha vinto: {N[won]}\nvisivo da solo: {N[d.loc[k, 'A visivo']]}")):
            a.imshow(Image.open(ge.abs_of(p)).convert("RGB")); a.axis("off"); a.set_title(c, fontsize=9, fontweight="normal")
        fig.tight_layout(); fig.savefig(EX / f"caso_{tag}.jpg", dpi=110); plt.close(fig)
        print(tag, k, "->", ref)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True); EX.mkdir(parents=True, exist_ok=True)
    charts(); examples()
