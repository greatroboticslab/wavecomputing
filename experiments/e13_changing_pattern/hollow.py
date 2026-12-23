r"""E13: the hollow block as it is, a wall, 19 mm in all with air inside, and a second wall. Plan: lab notebook entry (at).

    python -P hollow.py --out ../../results/e13 [--photons 60000] [--jobs 6]

The thickness of the wall, its scattering and its absorption are chosen by the BRIGHTNESS of the green spot alone (40 to 250
px from the centre). For every wall the same photons also give the growth Q of the pattern change with distance, for a change
of the laser's wavelength (all of the path counts, in plastic and in air) and for a change of the plastic where the light is
absorbed (laser_or_piece.py explains both). Nothing is fitted to the pattern except the size of the change, in the near zone.

Not in the model: the block's side walls, light that comes back from the table below, unevenness of the print.
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import changing_pattern as cp  # noqa: E402
import laser_or_piece as lp  # noqa: E402
import theory  # noqa: E402

HEIGHT = 19.0                                                            # mm, session log of 22 December
WALLS = (0.8, 1.2, 1.8, 2.4, 3.2)                                        # mm
SCATTER, ABSORB = (0.7, 1.5, 3.0, 6.0), (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)           # 1/mm
LONGEST = 600.0                                                          # mm of plastic, or of air / index
NR, NZ, CELL = 150, 191, 0.1                                             # tally: 15 mm outwards, 19 mm down
N = lp.INDEX


def walk(musp, wall, photons, seed, score):
    """returns, for the photons that come back out at the top: number, exit radius, path in plastic, whole path / index"""
    rng = np.random.default_rng(seed)
    ids = np.arange(photons)
    p, u = np.zeros((photons, 3)), np.zeros((photons, 3))
    p[:, :2] = rng.normal(0, lp.BEAM / 2, (photons, 2))
    u[:, 2] = 1.0
    reg = np.zeros(photons, np.int8)                                     # 0 upper wall, 1 air, 2 lower wall
    mp, opl = np.zeros(photons), np.zeros(photons)
    top = np.array([0.0, wall, HEIGHT - wall])
    bottom = np.array([wall, HEIGHT - wall, HEIGHT])
    out, lost, crossed = [], 0, np.zeros(photons, bool)
    while len(ids):
        air = reg == 1
        far = np.where(u[:, 2] > 0, bottom[reg] - p[:, 2], p[:, 2] - top[reg]) / np.maximum(np.abs(u[:, 2]), 1e-9)
        L = np.where(air, np.inf, rng.exponential(1.0 / musp, len(ids)))
        edge = L >= far
        L = np.minimum(L, far)
        w = ~air
        if w.any():
            for j in range(lp.SUB):
                score(p[w] + u[w] * (L[w] * (j + 0.5) / lp.SUB)[:, None], L[w] / lp.SUB, mp[w] + L[w] * (j + 0.5) / lp.SUB, ids[w])
        p = p + u * L[:, None]
        mp = mp + np.where(air, 0, L)
        opl = opl + np.where(air, L / N, L)
        crossed[ids[air]] = True
        # at an edge: Fresnel; the share reflected is the same from both sides, so it is always worked out from inside
        inside = np.abs(u[:, 2])
        c_in = np.where(air, np.sqrt(1 - (1 - inside ** 2) / N ** 2), inside)
        back = edge & (rng.random(len(ids)) < lp.fresnel(np.clip(c_in, 0, 1)))
        thru = edge & ~back
        down = u[:, 2] > 0
        leave = thru & (reg == 0) & ~down
        gone = thru & (reg == 2) & down
        out.append((ids[leave], np.hypot(p[leave, 0], p[leave, 1]), mp[leave], opl[leave]))
        lost += int(gone.sum())
        u[back, 2] *= -1
        ref = thru & ~leave & ~gone
        k = np.where(air, 1 / N, N)
        s = u[ref, :2] * k[ref, None]
        u[ref, :2] = s
        u[ref, 2] = np.sign(u[ref, 2]) * np.sqrt(np.maximum(1 - (s ** 2).sum(1), 1e-12))
        reg[ref] = np.where(air[ref], np.where(down[ref], 2, 0), 1)
        turn = ~edge
        c, f = rng.uniform(-1, 1, turn.sum()), rng.uniform(0, 2 * np.pi, turn.sum())
        s = np.sqrt(1 - c * c)
        u[turn] = np.stack([s * np.cos(f), s * np.sin(f), c], 1)
        go = ~leave & ~gone & (opl < LONGEST)
        p, u, reg, mp, opl, ids = p[go], u[go], reg[go], mp[go], opl[go], ids[go]
    i, r, m, o = (np.concatenate([q[k] for q in out]) for k in range(4))
    return i, r, m, o, crossed[i], lost / photons


def cell(q):
    a = np.minimum((np.hypot(q[:, 0], q[:, 1]) / CELL).astype(np.int64), NR)
    return a * (NZ + 1) + np.clip((q[:, 2] / CELL).astype(np.int64), 0, NZ)


def one(job):
    musp, wall, photons, seed, spots, core, near = job
    size = (NR + 1) * (NZ + 1)
    H = np.zeros((len(ABSORB), size))

    def tally(q, dl, sofar, ids):
        k = cell(q)
        for i, m in enumerate(ABSORB):
            H[i] += np.bincount(k, np.exp(-m * sofar) * dl, size)

    walk(musp, wall, photons, seed, tally)
    vol = np.pi * CELL ** 3 * np.repeat(2 * np.arange(NR + 1) + 1, NZ + 1)
    h = H * np.array(ABSORB)[:, None] / photons / vol
    h.reshape(len(ABSORB), NR + 1, NZ + 1)[:, NR, :] = 0
    J = np.zeros((len(ABSORB), photons))

    def along(q, dl, sofar, ids):
        k = cell(q)
        for i in range(len(ABSORB)):
            J[i, ids] += h[i][k] * dl

    i, r, m, o, crossed, lost = walk(musp, wall, photons, seed, along)
    J = J[:, i]
    px = r * lp.PX
    edges = np.array(EDGES)
    area = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    which = np.digitize(px, edges) - 1
    ring = {z: (px >= z[0]) & (px < z[1]) for z in lp.NEAR + lp.FAR}

    def change(phase, w, zones):
        v = [np.abs((w[ring[z]] * np.exp(1j * phase[ring[z]])).sum() / w[ring[z]].sum()) ** 2 for z in zones]
        return float(np.mean(-np.log(np.maximum(v, 1e-6))))

    rows = []
    for a, mua in enumerate(ABSORB):
        w = np.exp(-mua * m)
        ok = (which >= 0) & (which < len(area))
        R = np.bincount(which[ok], w[ok], len(area)) / area
        # light thrown outwards by the lens, as on steel: a fixed share of all light inside 250 px
        R = R + np.array(core) * w[px < 250].sum()
        rec = {"scattering": musp, "wall": wall, "absorption": mua, "lost_below": lost, "photons_far": int(sum(ring[z].sum() for z in lp.FAR)),
               "share_through_the_hollow": [float(w[k & crossed].sum() / w[k].sum()) for k in (np.any([ring[z] for z in zz], 0) for zz in (lp.NEAR, lp.FAR))]}
        rec["brightness_misfit"] = []
        for s in spots:
            d = np.log(R / np.array(s))
            d = d[FIT]
            rec["brightness_misfit"].append(float(np.sqrt(np.mean((d - d.mean()) ** 2))))
        for name, x in (("wavelength", o), ("piece", J[a])):
            mean = np.average(x, weights=w)
            unit = x / mean
            f = lambda q: change(np.exp(q) * unit, w, lp.NEAR) - near
            grid = np.linspace(-7, 5, 49)
            v = [f(q) for q in grid]
            k = next((n for n in range(len(v) - 1) if v[n] < 0 <= v[n + 1]), None)
            if k is None:
                rec[name] = None
                continue
            q = np.exp(brentq(f, grid[k], grid[k + 1], xtol=1e-3))
            rec[name] = {"Q": change(q * unit, w, lp.FAR) / near}
            if name == "wavelength":
                rec[name]["pm"] = theory.picometres(float(q / mean), lp.GREEN, N)
                rec[name]["by_ring"] = [change(q * unit, w, (z,)) for z in lp.NEAR + lp.FAR]
        rows.append(rec)
    return rows


EDGES = [20, 25, 30, 36, 42, 50, 60, 70, 80, 95, 110, 130, 150, 175, 200, 230, 250]
FIT = slice(4, None)                                                      # rings from 42 px outwards


def rings_of(light):
    r = np.arange(len(light)) + 0.5
    return [float(np.average(np.array(light)[(r >= lo) & (r < hi)], weights=r[(r >= lo) & (r < hi)])) for lo, hi in zip(EDGES[:-1], EDGES[1:])]


def main(a):
    with open(os.path.join(a.out, "profiles.json"), encoding="utf-8") as fh:
        P = json.load(fh)["spots"]
    spots = [rings_of(q["light"]) for q in P if q["object"] == "white plastic 01" and q["laser"] == 4]
    steel = [np.array(q["light"]) for q in P if q["object"] == "bare stainless steel 01" and q["laser"] == 4 and q["group"] == 1]
    r = np.arange(250) + 0.5
    core = np.mean([np.array(rings_of(s)) / (2 * np.pi * r * s[:250]).sum() for s in steel], 0).tolist()
    m = next(q for q in lp.measured(a.out) if q["id"].startswith("white-plastic-01"))
    print("hollow block, green: measured growth %.2f +- %.2f, near %.2f; %d placements, %d steel photos" % (m["Q"], m["Q_error"], m["near"], len(spots), len(steel)))
    jobs = [(s, w, a.photons, 100 + 10 * i + j, spots, core, m["near"]) for i, s in enumerate(SCATTER) for j, w in enumerate(WALLS)]
    jobs.sort(key=lambda q: -q[0])
    with Pool(a.jobs) as p:
        rows = [q for part in p.imap_unordered(one, jobs, chunksize=1) for q in part]
    rows.sort(key=lambda q: np.mean(q["brightness_misfit"]))
    print("best by brightness alone:")
    for q in rows[:14]:
        print("  wall %.1f mm scattering %.1f absorption %.4f: brightness off by %s; growth wavelength %s, piece %s; through the hollow: near %.0f%%, far %.0f%%; %d photons far" % (
            q["wall"], q["scattering"], q["absorption"], " ".join("%.1f%%" % (100 * v) for v in q["brightness_misfit"]),
            "%.2f (%.2f pm)" % (q["wavelength"]["Q"], q["wavelength"]["pm"]) if q["wavelength"] else "--", "%.2f" % q["piece"]["Q"] if q["piece"] else "--",
            100 * q["share_through_the_hollow"][0], 100 * q["share_through_the_hollow"][1], q["photons_far"]))
    allq = [q["wavelength"]["Q"] for q in rows if q["wavelength"]]
    print("over all %d walls: wavelength %.2f to %.2f, piece %.2f to %.2f" % (len(rows), min(allq), max(allq), min(q["piece"]["Q"] for q in rows if q["piece"]), max(q["piece"]["Q"] for q in rows if q["piece"])))
    cp.write(a.out, "hollow.json", {"measured": m, "height_mm": HEIGHT, "photons": a.photons, "walls": rows})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="../../results/e13")
    p.add_argument("--photons", type=int, default=60000)
    p.add_argument("--jobs", type=int, default=6)
    main(p.parse_args())
