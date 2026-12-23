r"""E13: the speckle numbers of entry (ap) measured again, without the slope of the spot.

    python -P recheck_e12.py selftest --out ../../results/e13
    python -P recheck_e12.py real <folder wave_pilot> --out ../../results/e13 --jobs 4

E12 divided the light by a blurred copy of itself (Gaussian, 12 or 20 px). Where a spot falls off within that distance
the blurred copy is not the true mean: what is left over is the spot's own slope, it is the same in both photos, and it
counts as speckle (K too high) and as a pattern that both photos share (match too high). Here the light is first divided
by the spot's radial profile. selftest shows the size of the error on synthetic spots whose two photos have nothing in
common; real gives both versions for every piece, in the same pixels.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import changing_pattern as cp  # noqa: E402
from changing_pattern import fl  # noqa: E402

LO, HI = 1.5, 3.5             # the window of E12: mean light of the neighbourhood in that exposure


def both(la, lb, prof, r, sigma):
    """K^2 of the two photos and their match, as in E12 ("slope in") and with the profile divided out ("slope out")"""
    m = fl.blur(0.5 * (la + lb), sigma)
    reg = (m >= LO) & (m <= HI) & (r >= 12) & (r < cp.R_MAX)
    n = int(reg.sum())
    if n < 500:
        return None
    out = {"pixels": n, "radius": float(r[reg].mean())}
    a, b = la[reg] / m[reg] - 1, lb[reg] / m[reg] - 1
    out["slope_in"] = {"k2": float(0.5 * ((a ** 2).mean() + (b ** 2).mean())), "match": float((a * b).mean() / np.sqrt((a ** 2).mean() * (b ** 2).mean()))}
    m2 = np.maximum(fl.blur(0.5 * (la + lb) / prof, sigma), 1e-6) * prof
    a, b = la[reg] / m2[reg] - 1, lb[reg] / m2[reg] - 1
    out["slope_out"] = {"k2": float(0.5 * ((a ** 2).mean() + (b ** 2).mean())), "match": float((a * b).mean() / np.sqrt((a ** 2).mean() * (b ** 2).mean()))}
    return out


def one(job):
    cap, ch, root = job
    lut = fl.luts(root)
    light, r, phi = cp.spot(cap, ch, lut)
    prof = cp.profile(light, r)
    rows = []
    for i, e in enumerate(cap["exposures"]):
        if e["fourcc"] != "YUY2":
            continue
        tab = lut["YUY2"]["table"]
        ga, gb = fl.grey(cap, ch, i, 1), fl.grey(cap, ch, i, 2)
        sig = cp.sigma_of(cap["session_group"])
        q = both(tab[ga], tab[gb], prof, r, sig)
        if q:
            m = fl.blur(0.5 * (tab[ga] + tab[gb]), sig)
            reg = (m >= LO) & (m <= HI) & (r >= 12) & (r < cp.R_MAX)
            if ((ga >= fl.CLIP) | (gb >= fl.CLIP))[reg].mean() > 0.03:             # left out in (ap) too
                continue
            rows.append(dict(q, id=cap["id"], object=cap["object"], group=cap["session_group"], laser=ch, exposure=e["tag"]))
    return rows


def pool(rows, key):
    n = np.array([q["pixels"] for q in rows], float)
    k2 = np.array([q[key]["k2"] for q in rows])
    m = np.array([q[key]["match"] for q in rows])
    return float(np.sqrt((n * k2).sum() / n.sum())), float((n * k2 * m).sum() / (n * k2).sum())


def real(a):
    jobs = [(c, ch, a.root) for c in fl.captures(a.root) for ch in c["channels"]]
    with Pool(a.jobs) as p:
        rows = sum(p.map(one, jobs), [])
    out = []
    order = []
    for q in rows:
        k = (q["group"], q["object"])
        if k not in order:
            order.append(k)
    print("%-26s %1s %-6s | %-28s | %-28s" % ("piece", "g", "light", "as in (ap): K, same pattern", "slope taken out: K, same pattern"))
    for g, obj in order:
        for name, chs in (("red", (1, 2)), ("green", (4,))):
            rec = {"group": g, "object": obj, "light": name}
            for key in ("slope_in", "slope_out"):
                ks, ms = [], []
                for i in sorted({q["id"] for q in rows if q["object"] == obj and q["group"] == g}):
                    for ch in chs:
                        v = [q for q in rows if q["id"] == i and q["laser"] == ch]
                        if v:
                            k, m = pool(v, key)
                            ks.append(k)
                            ms.append(m)
                rec[key] = {"K": ks, "match": ms}
            out.append(rec)
            f = lambda v: "%.2f to %.2f" % (min(v), max(v)) if v else "-"
            print("%-26s %d %-6s | %-14s %-14s | %-14s %-14s" % (obj, g, name, f(rec["slope_in"]["K"]), f(rec["slope_in"]["match"]),
                                                              f(rec["slope_out"]["K"]), f(rec["slope_out"]["match"])))
    cp.write(a.out, "recheck_e12.json", {"pieces": out, "rows": rows})


def selftest(a):
    """a narrow and a wide spot; the two photos have independent speckle of true contrast 0.7, so the match should be 0"""
    rng = np.random.default_rng(5)
    shape = (560, 560)
    r, _ = cp.geometry(shape, 279.5, 279.5)
    tab = np.interp(np.arange(256), cp.CURVE["level"], cp.CURVE["light"])
    tab[0] = 0.0
    spots = {"narrow (as on steel)": 900 * np.exp(-2 * r ** 2 / 18.0 ** 2) + 2.0 * np.exp(-r / 14.0) * 3, "wide (as in a glow)": 60 * np.exp(-2 * r ** 2 / 30.0 ** 2) + 9.0 * np.exp(-r / 45.0)}
    out = {}
    for name, prof0 in spots.items():
        acc = []
        for _ in range(a.reps):
            ph = []
            for _ in range(2):
                I = 0.5 * (np.abs(cp.field(shape, 4.2, rng)) ** 2 + np.abs(cp.field(shape, 4.2, rng)) ** 2)
                ph.append(tab[cp.photo(I * prof0, rng)])
            pr = cp.profile(0.5 * (ph[0] + ph[1]), r)
            q = both(ph[0], ph[1], pr, r, 12.0)
            if q:
                acc.append(q)
        if not acc:
            print(name, "no pixels")
            continue
        out[name] = {k: {m: float(np.mean([q[k][m] for q in acc])) for m in ("k2", "match")} for k in ("slope_in", "slope_out")}
        out[name]["pixels"] = float(np.mean([q["pixels"] for q in acc]))
        print("%-24s pixels %5d   as in (ap): K %.2f match %+.2f    slope taken out: K %.2f match %+.2f   (true: K 0.71, match 0)"
              % (name, out[name]["pixels"], np.sqrt(out[name]["slope_in"]["k2"]), out[name]["slope_in"]["match"],
                 np.sqrt(out[name]["slope_out"]["k2"]), out[name]["slope_out"]["match"]))
    cp.write(a.out, "recheck_selftest.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["selftest", "real"])
    p.add_argument("root", nargs="?")
    p.add_argument("--out", default="../../results/e13")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--reps", type=int, default=12)
    a_ = p.parse_args()
    {"selftest": selftest, "real": real}[a_.step](a_)
