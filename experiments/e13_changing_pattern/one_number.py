r"""E13, test 4: is one hidden number per photo enough to explain all the matches? Plan: lab notebook entry (ar).

    python -P one_number.py selftest --out ../../results/e13                    synthetic photo sets with a known answer
    python -P one_number.py real --cache <dir> --out ../../results/e13          the two white blocks (and the other pieces, for information)

Six photos per spot: exposures 2, 3, 4 (normal format), two each. Every pair at the same or at neighbouring exposures (11
pairs), every ring in which both photos have a mean light between 0.35 and 5 of 16.

    match = a x exp(-c(ring) x D(pair)^p)

a = 0.985 for two photos of the same exposure (steel) and 0.985 x (0.8 to 1, one number per step) between exposures;
p between 0.5 and 2. The versions of D:
    free      one number for each of the 11 pairs
    line      D = |x_k - x_l|, one number per photo: the wavelength of the laser, or anything else that has one dimension
    one way   the same with x never going back: a piece that settles
Misfit = root mean square of (match - model) / error, error^2 = (leave-out error)^2 + 0.03^2.

The plan judges "line" by the ratio of the misfits (at most 1.25 on 9 of 12 spots). The self-test, run before any real pair was
fitted, showed that this limit is too strict: "free" has six numbers more to play with, and only about half of the synthetic
sets that do have one number per photo stay within it (35 of 72). None of the sets with two numbers does (0 of 24). The count out
of 12 is therefore also read against these two shares ("shares" in one_number_selftest.json). F = (gain per extra number) /
(scatter that is left) is given where at least 8 values are left over, with the limit that 95% of the one-number sets stay under.
"""
import argparse
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import changing_pattern as cp

PHOTOS = ["21", "22", "31", "32", "41", "42"]
PAIRS = [(k, l) for k, l in itertools.combinations(range(6), 2) if abs(int(PHOTOS[k][0]) - int(PHOTOS[l][0])) <= 1]
LEVELS = (0.35, 5.0)
TOP, FLOOR = 0.985, 0.03


def measure(res, mean, group=1):
    """match and error for every ring and pair that can be used"""
    r = cp.grid()
    ax = np.arange(2 * cp.HALF + 1) - cp.HALF
    phi = np.arctan2(*np.meshgrid(ax, ax, indexing="ij"))
    sec = np.floor((phi + np.pi) / (2 * np.pi) * cp.SECTORS).astype(int) % cp.SECTORS
    rows = []
    for n, (lo, hi) in enumerate(zip(cp.RINGS[:-1], cp.RINGS[1:])):
        ring = (r >= lo) & (r < hi) & np.isfinite(res["21"]) & np.isfinite(res["42"])
        if ring.sum() < 200:
            continue
        s = sec[ring]
        V = {k: res[k][ring].astype(float) for k in PHOTOS}
        lev = {k: float(np.nanmean(mean[k][ring])) for k in PHOTOS}
        for k, l in PAIRS:
            a, b = PHOTOS[k], PHOTOS[l]
            if not (LEVELS[0] <= lev[a] <= LEVELS[1] and LEVELS[0] <= lev[b] <= LEVELS[1]):
                continue
            x, y = V[a] - V[a].mean(), V[b] - V[b].mean()
            sxy, sxx, syy = (np.bincount(s, w, minlength=cp.SECTORS) for w in (x * y, x * x, y * y))
            m = sxy.sum() / np.sqrt(sxx.sum() * syy.sum())
            jk = (sxy.sum() - sxy) / np.sqrt((sxx.sum() - sxx) * (syy.sum() - syy))
            rows.append({"ring": n, "radius": float(r[ring].mean()), "k": k, "l": l, "match": float(m),
                         "error": float(np.sqrt((cp.SECTORS - 1) / cp.SECTORS * ((jk - jk.mean()) ** 2).sum()))})
    return rows


def fit(rows):
    """the three versions; returns misfits, positions of the line and the pairs' distances"""
    y = np.array([q["match"] for q in rows])
    e = np.sqrt(np.array([q["error"] for q in rows]) ** 2 + FLOOR ** 2)
    rings = sorted({q["ring"] for q in rows})
    ri = np.array([rings.index(q["ring"]) for q in rows])
    pi = np.array([PAIRS.index((q["k"], q["l"])) for q in rows])
    K, L = np.array([q["k"] for q in rows]), np.array([q["l"] for q in rows])
    step = np.array([0 if PHOTOS[k][0] == PHOTOS[l][0] else int(PHOTOS[k][0]) - 1 for k, l in zip(K, L)])      # 0, 1 (2-3), 2 (3-4)
    nr = len(rings)

    def unpack(t):
        c = np.exp(t[:nr])
        p = 0.5 + 1.5 / (1 + np.exp(-np.clip(t[nr], -30, 30)))
        a = TOP * np.array([1.0, 0.8 + 0.2 / (1 + np.exp(-np.clip(t[nr + 1], -30, 30))), 0.8 + 0.2 / (1 + np.exp(-np.clip(t[nr + 2], -30, 30)))])
        return c, p, a, t[nr + 3:]

    def model(t, kind):
        c, p, a, d = unpack(t)
        if kind == "free":
            D = np.exp(d)[pi]
        else:
            x = np.concatenate([[0.0], np.cumsum(np.exp(d)) if kind == "one way" else d])
            D = np.abs(x[K] - x[L])
        return a[step] * np.exp(-c[ri] * np.maximum(D, 1e-9) ** p)

    def res(t, kind):
        # weak pulls: the scale of c and D is not separate, and neighbouring rings change smoothly
        c = t[:nr]
        return np.concatenate([(model(t, kind) - y) / e, [0.3 * c.mean()], 0.05 * np.diff(c, 2) if nr > 2 else []])

    # a first look at each pair's distance, from its average
    base = np.array([np.mean([-np.log(np.clip(q["match"] / TOP, 0.03, 0.999)) for q in rows if PAIRS.index((q["k"], q["l"])) == n] or [0.5]) for n in range(len(PAIRS))])
    t0 = np.concatenate([np.zeros(nr), [0.0, 0.5, 0.5], np.log(np.maximum(base, 0.02))])
    free = least_squares(res, t0, args=("free",), max_nfev=200)
    c, p, a, d = unpack(free.x)
    dist = {PAIRS[n]: float(np.exp(d[n])) for n in range(len(PAIRS))}

    one = None
    for q0 in (0.05, 0.5):
        inc = np.log(np.maximum([dist[(0, 1)], q0 * dist[(1, 2)], dist[(2, 3)], q0 * dist[(3, 4)], dist[(4, 5)]], 0.01))
        f = least_squares(res, np.concatenate([free.x[:nr + 3], inc]), args=("one way",), max_nfev=200)
        if one is None or f.cost < one.cost:
            one = f
    # the line contains "one way" as a special case, so it also starts from there
    best = least_squares(res, np.concatenate([one.x[:nr + 3], np.cumsum(np.exp(one.x[nr + 3:]))]), args=("line",), max_nfev=200)
    for s in itertools.product((1, -1), repeat=4):
        x = [0.0, dist[(0, 1)]]
        x.append(x[0] + s[0] * dist[(0, 2)])
        x.append(x[2] + s[1] * dist[(2, 3)])
        x.append(x[2] + s[2] * dist[(2, 4)])
        x.append(x[4] + s[3] * dist[(4, 5)])
        f = least_squares(res, np.concatenate([free.x[:nr + 3], x[1:]]), args=("line",), max_nfev=80)
        if f.cost < best.cost:
            best = f
    # and "free" contains the line
    d = np.abs(np.subtract.outer(np.concatenate([[0.0], best.x[nr + 3:]]), np.concatenate([[0.0], best.x[nr + 3:]])))
    again = least_squares(res, np.concatenate([best.x[:nr + 3], np.log(np.maximum([d[q] for q in PAIRS], 1e-3))]), args=("free",), max_nfev=200)
    free = again if again.cost < free.cost else free
    mis = lambda f, k: float(np.sqrt(np.mean(((model(f.x, k) - y) / e) ** 2)))
    left = len(y) - (nr + 3 + len(PAIRS) - 1)
    F = (mis(best, "line") ** 2 - mis(free, "free") ** 2) / (len(PAIRS) - 5) / (mis(free, "free") ** 2 / left) if left >= 8 else float("nan")
    c, p, a, d = unpack(best.x)
    x = np.concatenate([[0.0], d])
    if x[1] < 0:
        x = -x
    return {"data": len(y), "rings": nr, "F": float(F), "misfit": {"free": mis(free, "free"), "line": mis(best, "line"), "one way": mis(one, "one way")},
            "rms_line": float(np.sqrt(np.mean((model(best.x, "line") - y) ** 2))), "positions": x.tolist(), "power": float(p),
            "loss_between_exposures": (a[1:] / TOP).tolist(), "c": c.tolist(), "ring_radius": [float(np.mean([q["radius"] for q in rows if q["ring"] == n])) for n in rings],
            "predicted": model(best.x, "line").tolist()}


def averages(rows):
    """the mean match per pair over the rings that all four pairs between two exposures share (for P3)"""
    out = {}
    for s, (i, j) in enumerate(((0, 2), (2, 4))):
        four = {"11": (i, j), "22": (i + 1, j + 1), "12": (i, j + 1), "21": (i + 1, j)}
        have = [set(q["ring"] for q in rows if (q["k"], q["l"]) == v) for v in four.values()]
        common = set.intersection(*have) if have else set()
        if common:
            out["%s to %s" % (PHOTOS[i][0], PHOTOS[j][0])] = {n: float(np.mean([q["match"] for q in rows if (q["k"], q["l"]) == v and q["ring"] in common]))
                                                             for n, v in four.items()}
    return out


# ---------------------------------------------------------------------------------------------------------------------


def synthetic(job):
    """photos of one spot whose fields have the given correlations, ring by ring, through the measured tone curve"""
    name, seed, profile, scatter = job
    rng = np.random.default_rng(seed)
    r = cp.grid()
    shape = r.shape
    truth = {"one number, starts again": [0, 1.0, 0.1, 1.1, -0.1, 0.9], "one number, goes on": [0, 1.0, 0.9, 1.8, 1.5, 2.3],
             "one-way drift": [0, 0.6, 1.0, 1.6, 2.0, 2.6]}.get(name)
    two = {"two numbers": [(0, 0), (1.0, 0), (0.5, 0.9), (1.4, -0.3), (0.4, -0.8), (1.0, 0.9)]}.get(name)
    lam = np.interp(r, [10, 40, 80, 150, 250], [0.25, 0.9, 1.9, 3.0, 4.2])                  # how much a step of 1 changes the pattern
    bins = np.minimum((r / 5).astype(int), 50)
    mids = np.array([lam[bins == b].mean() for b in range(51)])
    fields = [np.stack([cp.field(shape, 4.2, rng) for _ in range(6)]) for _ in range(2)]
    I = np.zeros((6,) + shape)
    for b in range(51):
        if two is not None:
            X = np.array(two, float)
            g = np.exp(-0.5 * mids[b] * ((X[:, None] - X[None]) ** 2).sum(-1))
        else:
            x = np.array(truth, float)
            d = np.abs(x[:, None] - x[None])
            # a spread of path lengths (gamma law) gives |g|^2 = (1 + (lam d / 2)^2)^-2 : a one-dimensional law with a long tail
            g = (1 + (mids[b] * d / 2) ** 2) ** -1.0
        ev, U = np.linalg.eigh(g)
        root = U * np.sqrt(np.maximum(ev, 0))
        m = bins == b
        for F in fields:
            I[:, m] += 0.5 * np.abs(np.tensordot(root, F[:, m], 1)) ** 2
    prof = np.interp(r, np.arange(cp.HALF) + 0.5, profile)
    light = (1.0, 5.9113, 40.1524)
    tab = np.interp(np.arange(256), cp.CURVE["level"], cp.CURVE["light"])
    tab[0] = 0.0
    lin = [tab[cp.photo(I[k] * prof * light[k // 2], rng)] for k in range(6)]
    # the profile the analysis would use: from the photos, longest exposure that is not clipped
    merged = np.where(lin[4] < 13, 0.5 * (lin[4] + lin[5]) / light[2], np.where(lin[2] < 13, 0.5 * (lin[2] + lin[3]) / light[1], 0.5 * (lin[0] + lin[1])))
    pr = cp.profile(merged, r)
    R = [cp.residual(x, pr, 12.0) for x in lin]
    rows = measure({PHOTOS[k]: R[k][0] for k in range(6)}, {PHOTOS[k]: R[k][1] for k in range(6)})
    out = []
    for s in scatter:
        f = fit([dict(q, match=float(np.clip(q["match"] + s * rng.standard_normal(), -0.1, 1.0))) for q in rows])
        f.pop("predicted")
        out.append(f)
    return name, seed, truth, out


def selftest(a):
    with open(os.path.join(a.out, "profiles.json"), encoding="utf-8") as fh:
        P = json.load(fh)["spots"]
    names = ("one number, starts again", "one number, goes on", "one-way drift", "two numbers")
    profs = [next(q["light"] for q in P if q["id"] == i and q["laser"] == 1) for i in ("white-plastic-01_p1_g1", "white-plastic-02_p1_g1")]
    scatter = (0.0, 0.03, 0.06)
    jobs = [(n, 10 * s + k, profs[s % 2], scatter) for k, n in enumerate(names) for s in range(a.reps)]
    with Pool(a.jobs) as p:
        res = p.map(synthetic, jobs, chunksize=1)
    out = {}
    for n in names:
        out[n] = {"true_positions": next(t for m, _, t, _ in res if m == n)}
        for i, s in enumerate(scatter):
            fs = [f[i] for m, _, _, f in res if m == n]
            line = [f["misfit"]["line"] / f["misfit"]["free"] for f in fs]
            one = [f["misfit"]["one way"] / f["misfit"]["line"] for f in fs]
            out[n]["scatter %.2f" % s] = {"F": [f["F"] for f in fs], "line_over_free": line, "one_way_over_line": one, "misfit": [f["misfit"] for f in fs], "positions": [f["positions"] for f in fs]}
            q = lambda v: "%.2f (%.2f to %.2f)" % (np.median(v), min(v), max(v))
            print("%-26s scatter %.2f  line / free %s, up to 1.25 in %d of %d | F %s | one way / line %s, 1.5 or more in %d | misfit of line %s" % (
                n, s, q(line), sum(v <= 1.25 for v in line), len(fs), q([f["F"] for f in fs if f["F"] == f["F"]] or [np.nan]), q(one), sum(v >= 1.5 for v in one), q([f["misfit"]["line"] for f in fs])))
            if out[n]["true_positions"]:
                for f in fs[:2]:
                    x, t = np.array(f["positions"]), np.array(out[n]["true_positions"])
                    print("      true  %s\n      found %s" % (" ".join("%5.2f" % v for v in t / t[1]), " ".join("%5.2f" % v for v in x / x[1])))
    # limit of F: 95% of the synthetic sets with one number per photo (and some scatter, as real matches have) lie below it
    F = {n: np.concatenate([out[n]["scatter %.2f" % s]["F"] for s in scatter[1:]]) for n in names}
    limit = float(np.nanpercentile(np.concatenate([F[n] for n in names[:3]]), 95))
    out["F limit"] = limit
    share = lambda ns, k, ok: [int(sum(ok(v) for n in ns for s in scatter[1:] for v in out[n]["scatter %.2f" % s][k])), int(sum(len(out[n]["scatter %.2f" % s][k]) for n in ns for s in scatter[1:]))]
    out["shares"] = {"line within 1.25, one number per photo": share(names[:3], "line_over_free", lambda v: v <= 1.25),
                     "line within 1.25, two numbers": share(names[3:], "line_over_free", lambda v: v <= 1.25),
                     "one way 1.5 or more, laser starts again": share(names[:1], "one_way_over_line", lambda v: v >= 1.5),
                     "one way 1.5 or more, laser goes on": share(names[1:2], "one_way_over_line", lambda v: v >= 1.5),
                     "one way 1.5 or more, one-way drift": share(names[2:3], "one_way_over_line", lambda v: v >= 1.5)}
    print(json.dumps(out["shares"], indent=1))
    data = [f[1]["data"] for _, _, _, f in res]
    print("values per set: median %d (%d to %d)" % (np.median(data), min(data), max(data)))
    print("limit of F %.2f; two-number sets above it: %d of %d" % (limit, (F[names[3]] > limit).sum(), np.isfinite(F[names[3]]).sum()))
    cp.write(a.out, "one_number_selftest.json", out)


def real_one(job):
    folder, q = job
    z = cp.load(folder, q)
    rows = measure({k: z["r" + k] for k in PHOTOS}, {k: z["m" + k] for k in PHOTOS})
    rec = {"id": q["id"], "object": q["object"], "group": q["group"], "pose": q["pose"], "laser": q["laser"], "pairs": rows, "averages": averages(rows)}
    if len(rows) >= 25 and len({(r["k"], r["l"]) for r in rows}) == len(PAIRS):
        rec["fit"] = fit(rows)
    return rec


def real(a):
    with open(os.path.join(a.cache, "index.json"), encoding="utf-8") as fh:
        idx = json.load(fh)
    with Pool(a.jobs) as p:
        out = p.map(real_one, [(a.cache, q) for q in idx], chunksize=1)
    for r in out:
        if "fit" not in r:
            print("%-30s L%d  not enough pairs (%d)" % (r["id"], r["laser"], len(r["pairs"])))
            continue
        f, m = r["fit"], r["fit"]["misfit"]
        x = np.array(f["positions"]) / max(abs(f["positions"][1]), 1e-6)
        print("%-30s L%d data %3d  misfit free %.2f line %.2f one way %.2f | line/free %.2f F %5.2f one way/line %.2f | rms %.3f p %.2f | x %s" % (
            r["id"], r["laser"], f["data"], m["free"], m["line"], m["one way"], m["line"] / m["free"], f["F"], m["one way"] / m["line"], f["rms_line"], f["power"],
            " ".join("%5.2f" % v for v in x)))
    blocks = [r for r in out if r["object"] in ("white plastic 01", "white plastic 02")]
    p1 = [r["fit"]["misfit"]["line"] / r["fit"]["misfit"]["free"] <= 1.25 for r in blocks if "fit" in r]
    with open(os.path.join(a.out, "one_number_selftest.json"), encoding="utf-8") as fh:
        limit = json.load(fh)["F limit"]
    pf = [r["fit"]["F"] <= limit for r in blocks if "fit" in r and r["fit"]["F"] == r["fit"]["F"]]
    p2 = [r["fit"]["misfit"]["one way"] / r["fit"]["misfit"]["line"] >= 1.5 for r in blocks if "fit" in r]
    p3 = [v["21"] > max(v["12"], v["11"], v["22"]) for r in blocks if r["laser"] == 2 for v in r["averages"].values()]
    verdict = {"P1 line is enough (needs 9 of 12)": "%d of %d" % (sum(p1), len(p1)), "the same by F, limit %.2f" % limit: "%d of %d" % (sum(pf), len(pf)), "P2 going back is needed (needs 6 of 12)": "%d of %d" % (sum(p2), len(p2)),
               "P3 laser 2 goes on where it stopped (needs 7 of 8)": "%d of %d" % (sum(p3), len(p3))}
    print(json.dumps(verdict, indent=1))
    for r in blocks:
        for s, v in r["averages"].items():
            print("%-26s L%d  exposures %s   1-1 %.2f  2-2 %.2f  1-2 %.2f  2-1 %.2f" % (r["id"], r["laser"], s, v["11"], v["22"], v["12"], v["21"]))
    cp.write(a.out, "one_number.json", {"photos": PHOTOS, "verdict": verdict, "spots": out})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["selftest", "real"])
    p.add_argument("--out", default="../../results/e13")
    p.add_argument("--cache")
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--reps", type=int, default=4)
    a_ = p.parse_args()
    {"selftest": selftest, "real": real}[a_.step](a_)
