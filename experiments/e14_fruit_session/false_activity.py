r"""E14, questions 1 and 2: the leaf's green glow, and the "activity" that dead pieces show on this rig. Plan: notebook (av).

    python -P false_activity.py --cache <cache folder of E13> --out ../../results/e14

Biospeckle work on apples films the speckle pattern under a laser and takes 1 - (correlation of two frames) as the activity
of the fruit. E13 found that this rig's lasers move the pattern of dead pieces as well. This script puts a number on it: 1 -
correlation of two photos taken 0.3 s apart with the laser on, for every piece and laser, by distance from the beam, in
two ways:
    pattern   the spot's own shape is divided out first (E13's measure)
    plain     the ordinary correlation coefficient of the light in a window of 3 x 2 mm, as in Adamiak et al. (2012), once with
              the window on the spot and once beside it (centred 2.5 mm from the beam, mean of four sides)
Living pieces: one green leaf. Everything else is dead (the dead leaf and the foams can still move in the air).
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "e13_changing_pattern"))
import changing_pattern as cp  # noqa: E402
import theory  # noqa: E402

PX = theory.PX_PER_MM
ZONES = ((0.5, 1), (1, 2), (2, 3), (3, 5), (5, 8))                       # mm
LEVELS = (0.35, 5.0)
WINDOW = (int(round(3 * PX)), int(round(2 * PX)))                         # 3 x 2 mm
BESIDE = int(round(2.5 * PX))


def one(job):
    folder, q = job
    z = cp.load(folder, q)
    r = cp.grid()
    c = cp.HALF
    rec = {"id": q["id"], "object": q["object"], "group": q["group"], "laser": q["laser"], "pattern": [], "plain_on": None, "plain_beside": None}
    for lo, hi in ZONES:
        ring = (r >= lo * PX) & (r < hi * PX)
        best = None
        for e in "234":
            a, b, m = z["r" + e + "1"], z["r" + e + "2"], z["m" + e + "1"]
            ok = ring & np.isfinite(a) & np.isfinite(b)
            if ok.sum() < 300:
                continue
            lev = float(np.mean(m[ok]))
            if LEVELS[0] <= lev <= LEVELS[1] and (best is None or abs(np.log(lev / 1.5)) < abs(np.log(best[0] / 1.5))):
                best = (lev, 1 - float(cp.corr(a[ok].astype(float), b[ok].astype(float))), e)
        rec["pattern"].append(best[1] if best else None)
    light = {e: [(1 + z["r" + e + f].astype(float)) * z["m" + e + f] for f in "12"] for e in "1234"}
    h, w = WINDOW[1] // 2, WINDOW[0] // 2
    cut = lambda img, dy, dx: img[c + dy - h:c + dy + h + 1, c + dx - w:c + dx + w + 1]
    for e in "4321":                                                     # on the spot: the longest exposure with nothing near the limit
        x, y = (cut(v, 0, 0) for v in light[e])
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.mean() > 0.95 and np.nanmax(x[ok]) < 13 and np.nanmax(y[ok]) < 13:
            rec["plain_on"] = 1 - float(np.corrcoef(x[ok], y[ok])[0, 1])
            break
    side = []
    for dy, dx in ((0, BESIDE), (0, -BESIDE), (BESIDE, 0), (-BESIDE, 0)):
        best = None
        for e in "234":
            x, y = (cut(v, dy, dx) for v in light[e])
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.mean() < 0.9:
                continue
            lev = float(np.mean(x[ok]))
            if LEVELS[0] <= lev <= LEVELS[1] and np.max(x[ok]) < 13:
                best = 1 - float(np.corrcoef(x[ok], y[ok])[0, 1])
        if best is not None:
            side.append(best)
    if len(side) >= 2:
        rec["plain_beside"] = float(np.mean(side))
    return rec


def main(a):
    with open(os.path.join(a.cache, "index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)
    with Pool(a.jobs) as p:
        rows = p.map(one, [(a.cache, q) for q in idx], chunksize=1)
    names = []
    for q in rows:
        if q["object"] not in names:
            names.append(q["object"])
    table = {}
    f = lambda v: "  -- " if v is None else "%5.2f" % v
    print("1 - correlation of two photos 0.3 s apart. By distance (mm): " + "  ".join("%g-%g" % z for z in ZONES) + " | 3 x 2 mm window on the spot, beside it")
    for n in names:
        for ch in (1, 2, 4):
            Q = [q for q in rows if q["object"] == n and q["laser"] == ch]
            mean = lambda vals: (lambda v: float(np.mean(v)) if v else None)([x for x in vals if x is not None])
            t = {"pattern": [mean([q["pattern"][i] for q in Q]) for i in range(len(ZONES))], "plain_on": mean([q["plain_on"] for q in Q]),
                 "plain_beside": mean([q["plain_beside"] for q in Q]), "captures": len(Q)}
            table["%s | laser %d" % (n, ch)] = t
            print("%-26s L%d  %s | %s %s" % (n, ch, " ".join(f(v) for v in t["pattern"]), f(t["plain_on"]), f(t["plain_beside"])))
    # question 1: the leaf under green, light beyond 60 px against what the lens can add
    with open(os.path.join(a.out, "..", "e13", "profiles.json"), encoding="utf-8") as fh:
        P = json.load(fh)["spots"]
    r = np.arange(250) + 0.5

    def beyond(q, px):
        w = 2 * np.pi * r * np.array(q["light"])[:250]
        return float(w[r > px].sum() / w.sum())

    leaf = {}
    for q in P:
        if q["group"] == 1 and q["laser"] == 4 and q["object"] in ("bare stainless steel 01", "green leaf 01", "dead leaf 01", "cardboard 01"):
            leaf[q["id"]] = {"beyond_60px": beyond(q, 60), "beyond_100px": beyond(q, 100)}
            print("green laser, %-30s beyond 2 mm %.1f%%, beyond 3.4 mm %.1f%%" % (q["id"], 100 * beyond(q, 60), 100 * beyond(q, 100)))
    cp.write(a.out, "false_activity.json", {"zones_mm": ZONES, "window_px": WINDOW, "beside_px": BESIDE, "table": table, "spots": rows, "leaf_under_green": leaf})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cache", required=True)
    p.add_argument("--out", default="../../results/e14")
    p.add_argument("--jobs", type=int, default=6)
    main(p.parse_args())
