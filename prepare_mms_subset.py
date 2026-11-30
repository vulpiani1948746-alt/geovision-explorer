"""Split reference/test di data/mms_full senza leakage.

Le immagini vengono raggruppate per "sorgente":
  - IMG_0996_frame_155.jpg            -> frame del video IMG_0996
  - 1776482955_2024年06月11日_...jpg   -> foto social del 2024-06-11
Tutte le immagini di un gruppo finiscono dallo stesso lato, così frame quasi identici
non compaiono sia in reference sia in test.

Per ogni luogo si mettono in test circa --test-frac delle immagini, scegliendo gruppi interi
a caso (seed fisso). Per limitare i tempi si può sottocampionare (--max-per-group).
"""
import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

SRC = Path("data/mms_full")
REF = Path("data/mms_full_reference")
TEST = Path("data/mms_full_test")

VIDEO_RE = re.compile(r"^(IMG_\d+)_frame_(\d+)")
DATE_RE = re.compile(r"(\d{4})年(\d{2})月(\d{2})日")


def group_of(name: str) -> str:
    m = VIDEO_RE.match(name)
    if m:
        return m.group(1)
    d = DATE_RE.search(name)
    if d:
        return "date_" + "-".join(d.groups())
    return "file_" + name


def frame_index(name: str) -> int:
    m = VIDEO_RE.match(name)
    return int(m.group(2)) if m else 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--max-per-group", type=int, default=5,
                    help="max immagini per gruppo (frame equidistanti); 0 = tutte")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--random", action="store_true",
                    help="split casuale per immagine (con leakage), solo per confronto")
    args = ap.parse_args()

    if not SRC.exists():
        raise SystemExit(f"{SRC} non trovata: eseguire prima download_mms_subset.py")
    rng = random.Random(args.seed)
    for out in (REF, TEST):
        if out.exists():
            shutil.rmtree(out)

    tot_ref = tot_test = 0
    print(f"{'luogo':<9}{'gruppi':>7}{'ref':>6}{'test':>6}")
    for place_dir in sorted(d for d in SRC.iterdir() if d.is_dir()):
        groups = defaultdict(list)
        for p in place_dir.glob("*.jpg"):
            groups[group_of(p.name)].append(p)
        if len(groups) < 2:
            print(f"{place_dir.name:<9} saltato: un solo gruppo")
            continue

        # sottocampionamento: frame equidistanti in ogni gruppo
        for g, items in groups.items():
            items.sort(key=lambda p: (frame_index(p.name), p.name))
            k = args.max_per_group
            if k and len(items) > k:
                step = len(items) / k
                groups[g] = [items[int(i * step)] for i in range(k)]

        if args.random:  # ogni immagine diventa un gruppo a sé
            groups = {p.name: [p] for items in groups.values() for p in items}

        names = sorted(groups)
        rng.shuffle(names)
        total = sum(len(groups[g]) for g in names)
        test_groups, n_test = set(), 0
        for g in names:
            if n_test >= args.test_frac * total or len(test_groups) == len(names) - 1:
                break
            test_groups.add(g)
            n_test += len(groups[g])

        n_ref = 0
        for g in names:
            dest = (TEST if g in test_groups else REF) / place_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for p in groups[g]:
                shutil.copy2(p, dest / p.name)
            n_ref += 0 if g in test_groups else len(groups[g])
        tot_ref += n_ref
        tot_test += n_test
        print(f"{place_dir.name:<9}{len(names):>7}{n_ref:>6}{n_test:>6}")
    print(f"Totale: reference {tot_ref}, test {tot_test}")


if __name__ == "__main__":
    main()
